/*
 * MRCPP, a numerical library based on multiresolution analysis and
 * the multiwavelet basis which provide low-scaling algorithms as well as
 * rigorous error control in numerical computations.
 * Copyright (C) 2021 Stig Rune Jensen, Jonas Juselius, Luca Frediani and contributors.
 *
 * This file is part of MRCPP.
 *
 * MRCPP is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * MRCPP is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with MRCPP.  If not, see <https://www.gnu.org/licenses/>.
 *
 * For information on the complete list of contributors to MRCPP, see:
 * <https://mrcpp.readthedocs.io/>
 */

// Covariant maps of saved wavefunctions (b_mv2_belike with SAVE_TREES): Kramers gauge fix (keep J_z = +1/2), J, K, s, p, rho, beta (local Yvon-Takabayasi angle),
// small-component fraction and the Fierz residuals, sampled on planes and on a coarse 3D grid, written as CSV at full precision (%.12e).
//   cov_maps compute <wavefunction.json> <outdir> [--scale a] [--extent e] [--n n] [--n3 n3] [--zslice z] [--pairsum 0|1]
//   cov_maps diff    <A.json> <B.json> <outdir> [same options]       (Delta J^0, Delta J, Delta K, Delta beta of A - B on the same points; real c against larger c)
//   cov_maps packed  <pack.json> <outdir> [options]                  (same CSV columns as compute, from the packed covariant trees Pi of SAVE_PACKED: no gauge fix, no covariant pass)
//   cov_maps packed-diff <A.json> <B.json> <outdir> [options]        (the diff of two packed sidecars)
// Options: ... --mask tau (beta, small fraction, K^0 and the Fierz residual are NaN where J^0 < tau max(J^0) of the sampled set; default 10 prec; a `masked` column is written)
//          --force 1 (accept a sidecar of a run that did not converge). The covariant files carry the column fierz_K2_plus_rho2 only from Pi (J^2 and J.K are used up by J^0 and K^0).
// Axes are sinh-spaced, z0 sinh(a t) / sinh(a): --scale a is the core resolution (a = 0 uniform), so the heavy core (~1e-2 bohr) and the valence (~1 bohr) can be
// plotted from the same file. Files written: <outdir>/<stem>_orb<a>_{xz,xy,xyz}.csv, <outdir>/<stem>_gauge.csv and, for diff, <outdir>/diff_<stemA>_orb<a>_*.csv.
// The saved sidecar must match the MRA built here (box, order, depth): checked before loading.
#include "BenchCommon.h"
#include "Sidecar.h"

#include "core/InterpolatingBasis.h"
#include "mv/Covariants.h"
#include "mv/KramersGauge.h"
#include "mv/biquat.h"
#include "operators/ABGVOperator.h"
#include "trees/BoundingBox.h"
#include "trees/MultiResolutionAnalysis.h"
#include "utils/Printer.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace mrcpp;
namespace mvn = mrcpp::mv;
using BQ = mv::Biquaternion;
using Tree = FunctionTree<3, BQ>;
using bench::Sidecar;
using bench::read_sidecar;

namespace {

// ---------------------------------------------------------------------------------------------------------------------------------
// Sampling grids
// ---------------------------------------------------------------------------------------------------------------------------------
struct Options {
    double scale{4.0}, extent{3.0}, zslice{0.0};
    int n{101}, n3{24};
    bool pairsum{true}, force{false};
    double mask{-1.0}; ///< tau of the mask J^0 < tau max(J^0); negative: 10 prec
};
std::vector<double> saxis(double lo, double hi, int n, double a) {
    std::vector<double> v(n);
    if (a < 1.0e-9) {
        for (int i = 0; i < n; i++) v[i] = lo + (hi - lo) * i / (n - 1);
        return v;
    }
    const double Z0 = std::max(std::abs(lo), std::abs(hi));
    const double tlo = std::asinh(lo / Z0 * std::sinh(a)) / a, thi = std::asinh(hi / Z0 * std::sinh(a)) / a;
    for (int i = 0; i < n; i++) v[i] = Z0 * std::sinh(a * (tlo + (thi - tlo) * i / (n - 1))) / std::sinh(a);
    return v;
}
struct Grid {
    std::string name;
    std::vector<Coord<3>> pts;
};
Grid make_grid(const std::string &name, const std::vector<double> &x, const std::vector<double> &y, const std::vector<double> &z) {
    Grid g{name, {}};
    for (double zz : z)
        for (double yy : y)
            for (double xx : x) g.pts.push_back({xx, yy, zz});
    return g;
}
std::vector<Grid> make_grids(const Sidecar &s, const Options &o) {
    const double zlo = -o.extent, zhi = (s.zH > 0.0 ? s.zH : 0.0) + o.extent;
    const auto ax = saxis(-o.extent, o.extent, o.n, o.scale), az = saxis(zlo, zhi, o.n, o.scale);
    const auto ax3 = saxis(-o.extent, o.extent, o.n3, o.scale), az3 = saxis(zlo, zhi, o.n3, o.scale);
    return {make_grid("xz", ax, {0.0}, az), make_grid("xy", ax, ax, {o.zslice}), make_grid("xyz", ax3, ax3, az3)};
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Covariants of one orbital: DiracSetA (J^0, J, s, K) and DiracSetB (K^0, p, ...) trees; derived maps from the sampled channels
// ---------------------------------------------------------------------------------------------------------------------------------
struct Cov {
    double J0, Jx, Jy, Jz, s, p, rho, beta, small, K0, Kx, Ky, Kz, F1, F2, F3;
    bool masked{false};
};
Cov derive(const BQ &a, const BQ &b) {
    Cov c;
    c.J0 = a[0]; c.Jx = a[1]; c.Jy = a[2]; c.Jz = a[3]; c.s = a[4];
    c.Kx = a[5]; c.Ky = a[6]; c.Kz = a[7]; c.K0 = b[0]; c.p = b[1];
    c.rho = std::sqrt(c.s * c.s + c.p * c.p);
    c.beta = std::atan2(c.p, c.s);
    c.small = (c.J0 - c.s) / (2.0 * c.J0);
    const double J2 = c.J0 * c.J0 - (c.Jx * c.Jx + c.Jy * c.Jy + c.Jz * c.Jz), K2 = c.K0 * c.K0 - (c.Kx * c.Kx + c.Ky * c.Ky + c.Kz * c.Kz);
    c.F1 = std::abs(J2 - c.rho * c.rho);
    c.F2 = std::abs(K2 + c.rho * c.rho);
    c.F3 = std::abs(c.J0 * c.K0 - (c.Jx * c.Kx + c.Jy * c.Ky + c.Jz * c.Kz));
    return c;
}
/// Where J^0 < thr the angle beta = atan2(p, s), the small-component fraction, K^0 and the Fierz residuals mean nothing: NaN plus the masked flag
void mask_below(std::vector<Cov> &v, double tau, double prec) {
    double jmax = 0.0;
    for (const Cov &c : v) jmax = std::max(jmax, c.J0);
    const double thr = (tau >= 0.0 ? tau : 10.0 * prec) * jmax;
    const double nan = std::nan("");
    for (Cov &c : v) {
        if (c.J0 >= thr and c.J0 > 0.0) continue;
        c.masked = true;
        c.beta = c.small = c.K0 = c.F1 = c.F2 = c.F3 = nan;
    }
}
/// Cov from one point of a packed tree Pi (J^0 and J.K are used up by the unpacking, so only the K^2 Fierz residual is left; it fills fierz_K2_plus_rho2)
Cov from_packed(const BQ &P) {
    const mvn::CovariantPoint q = mvn::unpack_covariant_pack(P, 0.0);
    Cov c;
    c.J0 = q.J0; c.Jx = q.Jx; c.Jy = q.Jy; c.Jz = q.Jz; c.s = q.s; c.p = q.p; c.rho = q.rho; c.beta = q.beta; c.small = q.small;
    c.K0 = q.K0; c.Kx = q.Kx; c.Ky = q.Ky; c.Kz = q.Kz;
    c.F1 = 0.0; c.F2 = q.fierz; c.F3 = 0.0;
    return c;
}
const char *cov_header = "x,y,z,J0,Jx,Jy,Jz,s,p,rho,beta,small_fraction,K0,Kx,Ky,Kz,fierz_J2_minus_rho2,fierz_K2_plus_rho2,fierz_JK,masked";
void write_cov_row(std::FILE *f, const Coord<3> &r, const Cov &c) {
    std::fprintf(f, "%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%d\n", r[0], r[1], r[2], c.J0, c.Jx, c.Jy, c.Jz, c.s, c.p, c.rho, c.beta, c.small, c.K0, c.Kx, c.Ky, c.Kz, c.F1, c.F2, c.F3, c.masked ? 1 : 0);
}
const char *diff_header = "x,y,z,dJ0,dJx,dJy,dJz,dK0,dKx,dKy,dKz,ds,dp,dbeta";
std::FILE *open_csv(const std::string &path, const char *header) {
    std::FILE *f = std::fopen(path.c_str(), "w");
    if (f == nullptr) MSG_ABORT("cannot write " << path);
    std::fprintf(f, "%s\n", header);
    return f;
}

/// Covariants of all gauge-fixed representatives of a sidecar: sampled values of orbital a on grid g are returned in cov[a][g]
template <class Pk> struct Loaded {
    std::vector<std::unique_ptr<Tree>> U;
    std::vector<mvn::GaugeInfo> gauge;
};
template <class Pk> Loaded<Pk> load_and_fix(const Sidecar &s, MultiResolutionAnalysis<3> &mra, ABGVOperator<3> &D) {
    std::vector<std::unique_ptr<Tree>> raw;
    for (const std::string &f : s.files) {
        raw.push_back(std::make_unique<Tree>(mra));
        raw.back()->loadTree(s.dir + "/" + f);
        raw.back()->mwTransform(BottomUp); // idempotent for a compressed tree
        raw.back()->calcSquareNorm();
    }
    std::vector<Tree *> ptr;
    for (auto &t : raw) ptr.push_back(t.get());
    Loaded<Pk> L;
    L.U = mvn::fix_kramers_gauge<Pk>(s.prec, D, ptr, &L.gauge);
    return L;
}

template <class Pk> void covariant_trees(double prec, Tree &U, Tree &A, Tree &B) {
    mvn::covariants<mvn::DiracSetA<Pk>>(prec, A, U, -1, false, true); // from the grid of the spinor (R10)
    mvn::covariants<mvn::DiracSetB<Pk>>(prec, B, U, -1, false, true);
}

template <class Pk> int run_compute(const Sidecar &s, const std::string &outdir, const Options &o, MultiResolutionAnalysis<3> &mra) {
    ABGVOperator<3> D(mra, 0.0, 0.0);
    Loaded<Pk> L = load_and_fix<Pk>(s, mra, D);
    const std::vector<Grid> grids = make_grids(s, o);
    std::FILE *fg = open_csv(outdir + "/" + s.stem + "_gauge.csv", "orbital,jz_before,jz_after,offdiag,max_pair_J0_difference,max_pairsum_Jvec,max_pairsum_Kvec,max_pairsum_p");
    for (size_t a = 0; a < L.U.size(); a++) {
        Tree A(mra), B(mra);
        covariant_trees<Pk>(s.prec, *L.U[a], A, B);
        // pair sums: the partner T U has J vec, K vec and p of the opposite sign (time reversal), J^0 and s equal; a closed shell has no net current or spin
        double psJ = 0.0, psK = 0.0, psP = 0.0, ps0 = 0.0;
        if (o.pairsum) {
            Tree TU(mra), TA(mra), TB(mra);
            mvn::perm_add<BQ>(s.prec, TU, {{1.0, Pk::T_perm, L.U[a].get()}});
            covariant_trees<Pk>(s.prec, TU, TA, TB);
            for (const Grid &g : grids) {
                if (g.name != "xz") continue;
                for (const Coord<3> &r : g.pts) {
                    const Cov c = derive(A.evalf(r), B.evalf(r)), t = derive(TA.evalf(r), TB.evalf(r));
                    psJ = std::max(psJ, std::max({std::abs(c.Jx + t.Jx), std::abs(c.Jy + t.Jy), std::abs(c.Jz + t.Jz)}));
                    psK = std::max(psK, std::max({std::abs(c.Kx + t.Kx), std::abs(c.Ky + t.Ky), std::abs(c.Kz + t.Kz)}));
                    psP = std::max(psP, std::abs(c.p + t.p));
                    ps0 = std::max(ps0, std::abs(c.J0 - t.J0));
                }
            }
        }
        std::fprintf(fg, "%zu,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n", a, L.gauge[a].jz_before, L.gauge[a].jz_after, L.gauge[a].offdiag, ps0, psJ, psK, psP);
        for (const Grid &g : grids) {
            std::vector<Cov> v;
            for (const Coord<3> &r : g.pts) v.push_back(derive(A.evalf(r), B.evalf(r)));
            mask_below(v, o.mask, s.prec);
            std::FILE *f = open_csv(outdir + "/" + s.stem + "_orb" + std::to_string(a) + "_" + g.name + ".csv", cov_header);
            for (size_t i = 0; i < v.size(); i++) write_cov_row(f, g.pts[i], v[i]);
            std::fclose(f);
        }
        std::fprintf(stderr, "orbital %zu: Jz %.6f -> %.6f, nodes %d, covariant nodes %d\n", a, L.gauge[a].jz_before, L.gauge[a].jz_after, L.U[a]->getNNodes(), A.getNNodes() + B.getNNodes());
    }
    std::fclose(fg);
    return 0;
}

double wrap(double x) { return std::atan2(std::sin(x), std::cos(x)); }

void write_diff(const std::string &path, const Grid &g, const std::vector<Cov> &X, const std::vector<Cov> &Y) {
    std::FILE *f = open_csv(path, diff_header);
    for (size_t i = 0; i < g.pts.size(); i++) {
        const Coord<3> &r = g.pts[i];
        const Cov &x = X[i], &y = Y[i];
        std::fprintf(f, "%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n", r[0], r[1], r[2], x.J0 - y.J0, x.Jx - y.Jx, x.Jy - y.Jy, x.Jz - y.Jz, x.K0 - y.K0, x.Kx - y.Kx, x.Ky - y.Ky, x.Kz - y.Kz, x.s - y.s, x.p - y.p, wrap(x.beta - y.beta));
    }
    std::fclose(f);
}

template <class Pk> int run_diff(const Sidecar &sa, const Sidecar &sb, const std::string &outdir, const Options &o, MultiResolutionAnalysis<3> &mra) {
    if (sa.npairs != sb.npairs or sa.system != sb.system) MSG_ABORT("diff: the two sidecars are not the same system");
    ABGVOperator<3> D(mra, 0.0, 0.0);
    Loaded<Pk> La = load_and_fix<Pk>(sa, mra, D), Lb = load_and_fix<Pk>(sb, mra, D);
    const std::vector<Grid> grids = make_grids(sa, o);
    for (size_t a = 0; a < La.U.size(); a++) {
        Tree A1(mra), B1(mra), A2(mra), B2(mra);
        covariant_trees<Pk>(sa.prec, *La.U[a], A1, B1);
        covariant_trees<Pk>(sb.prec, *Lb.U[a], A2, B2);
        for (const Grid &g : grids) {
            std::vector<Cov> X, Y;
            for (const Coord<3> &r : g.pts) {
                X.push_back(derive(A1.evalf(r), B1.evalf(r)));
                Y.push_back(derive(A2.evalf(r), B2.evalf(r)));
            }
            mask_below(X, o.mask, sa.prec);
            mask_below(Y, o.mask, sb.prec);
            write_diff(outdir + "/diff_" + sa.stem + "_orb" + std::to_string(a) + "_" + g.name + ".csv", g, X, Y);
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Packed covariants Pi (b_mv2_belike with SAVE_PACKED): the trees are sampled and unpacked, nothing else is computed
// ---------------------------------------------------------------------------------------------------------------------------------
std::vector<std::unique_ptr<Tree>> load_packed(const Sidecar &s, MultiResolutionAnalysis<3> &mra) {
    if (s.content != "covariant_pack_v1") MSG_ABORT("sidecar " << s.path << " does not hold packed covariants (content '" << s.content << "'); use compute for spinors");
    std::vector<std::unique_ptr<Tree>> Pi;
    for (const std::string &f : s.files) {
        Pi.push_back(std::make_unique<Tree>(mra));
        Pi.back()->loadTree(s.dir + "/" + f);
        Pi.back()->mwTransform(BottomUp); // idempotent for a compressed tree
        Pi.back()->calcSquareNorm();
    }
    return Pi;
}
std::vector<Cov> sample_packed(Tree &Pi, const Grid &g, const Options &o, double prec) {
    std::vector<Cov> v;
    for (const Coord<3> &r : g.pts) v.push_back(from_packed(Pi.evalf(r)));
    mask_below(v, o.mask, prec);
    return v;
}

int run_packed(const Sidecar &s, const std::string &outdir, const Options &o, MultiResolutionAnalysis<3> &mra) {
    std::vector<std::unique_ptr<Tree>> Pi = load_packed(s, mra);
    const std::vector<Grid> grids = make_grids(s, o);
    for (size_t a = 0; a < Pi.size(); a++) {
        for (const Grid &g : grids) {
            const std::vector<Cov> v = sample_packed(*Pi[a], g, o, s.prec);
            std::FILE *f = open_csv(outdir + "/" + s.stem + "_orb" + std::to_string(a) + "_" + g.name + ".csv", cov_header);
            for (size_t i = 0; i < v.size(); i++) write_cov_row(f, g.pts[i], v[i]);
            std::fclose(f);
        }
        std::fprintf(stderr, "orbital %zu: packed nodes %d\n", a, Pi[a]->getNNodes());
    }
    return 0;
}

int run_packed_diff(const Sidecar &sa, const Sidecar &sb, const std::string &outdir, const Options &o, MultiResolutionAnalysis<3> &mra) {
    if (sa.npairs != sb.npairs or sa.system != sb.system) MSG_ABORT("packed-diff: the two sidecars are not the same system");
    std::vector<std::unique_ptr<Tree>> Pa = load_packed(sa, mra), Pb = load_packed(sb, mra);
    const std::vector<Grid> grids = make_grids(sa, o);
    for (size_t a = 0; a < Pa.size(); a++) {
        for (const Grid &g : grids) write_diff(outdir + "/diff_" + sa.stem + "_orb" + std::to_string(a) + "_" + g.name + ".csv", g, sample_packed(*Pa[a], g, o, sa.prec), sample_packed(*Pb[a], g, o, sb.prec));
    }
    return 0;
}

bool parse_options(int argc, char **argv, int first, Options &o) {
    for (int i = first; i < argc; i += 2) {
        if (i + 1 >= argc) return false;
        const std::string key = argv[i];
        const double v = std::atof(argv[i + 1]);
        if (key == "--scale") o.scale = v;
        else if (key == "--extent") o.extent = v;
        else if (key == "--n") o.n = static_cast<int>(v);
        else if (key == "--n3") o.n3 = static_cast<int>(v);
        else if (key == "--zslice") o.zslice = v;
        else if (key == "--pairsum") o.pairsum = v != 0.0;
        else if (key == "--mask") o.mask = v;
        else if (key == "--force") o.force = v != 0.0;
        else return false;
    }
    return true;
}

} // namespace

int main(int argc, char **argv) {
    bench::init_logging();
    if (argc < 4) MSG_ABORT("usage: cov_maps compute <wavefunction.json> <outdir> [options] | cov_maps diff <A.json> <B.json> <outdir> [options] | cov_maps packed <pack.json> <outdir> [options] | cov_maps packed-diff <A.json> <B.json> <outdir> [options]");
    const std::string mode = argv[1];
    const bool two = mode == "diff" or mode == "packed-diff";
    Options opt;
    Printer::init(0);
    BoundingBox<3> box(-4, {-1, -1, -1}, {2, 2, 2});
    if (mode != "compute" and mode != "packed" and not two) MSG_ABORT("mode must be compute, packed, diff or packed-diff");
    if (two and argc < 5) MSG_ABORT("bad option");
    if (not parse_options(argc, argv, two ? 5 : 4, opt)) MSG_ABORT("bad option");
    const Sidecar sa = read_sidecar(argv[2], opt.force);
    const std::string outdir = argv[two ? 4 : 3];
    InterpolatingBasis basis(sa.k);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    std::filesystem::create_directories(outdir);
    if (mode == "compute") {
        if (sa.content != "spinor") MSG_ABORT("compute needs a sidecar of saved spinors (SAVE_TREES); use packed for covariant packs");
        return sa.packing == "1B" ? run_compute<mvn::biquat::BiquatPacking>(sa, outdir, opt, mra) : run_compute<mvn::hestenes::HestenesPacking>(sa, outdir, opt, mra);
    }
    if (mode == "packed") return run_packed(sa, outdir, opt, mra);
    const Sidecar sb = read_sidecar(argv[3], opt.force);
    if (sa.k != sb.k or sa.packing != sb.packing) MSG_ABORT("diff: the two sidecars must have the same order and packing");
    if (mode == "packed-diff") return run_packed_diff(sa, sb, outdir, opt, mra);
    return sa.packing == "1B" ? run_diff<mvn::biquat::BiquatPacking>(sa, sb, outdir, opt, mra) : run_diff<mvn::hestenes::HestenesPacking>(sa, sb, outdir, opt, mra);
}
