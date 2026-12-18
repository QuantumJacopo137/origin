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

// B0' baseline, step 1: first-order Dirac iteration (theory.md section 2) for ONE hydrogen-like orbital.
// Four ComplexDouble trees per orbital (Dirac ordering: L-up, L-down, S-up, S-down).
// Build: see benchmarks/mv/build.sh. Run through tools/run_capped.sh.

#include "StartGuess.h"

#include "trees/FunctionTree.h"
#include "trees/FunctionTreeVector.h"
#include "trees/MultiResolutionAnalysis.h"
#include "core/InterpolatingBasis.h"
#include "treebuilders/add.h"
#include "treebuilders/apply.h"
#include "treebuilders/grid.h"
#include "treebuilders/multiply.h"
#include "treebuilders/project.h"
#include "operators/ABGVOperator.h"
#include "operators/HelmholtzOperator.h"
#include "utils/Printer.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sys/resource.h>
#include <memory>
#include <map>

using namespace mrcpp;
using Tree = FunctionTree<3, ComplexDouble>;
using TreeP = std::unique_ptr<Tree>;
using Spinor = std::array<TreeP, 4>;

static const ComplexDouble I_C(0.0, 1.0);
static std::map<std::string, bench::StageStats> stats;

struct Stage {
    std::string name;
    std::chrono::steady_clock::time_point t0;
    explicit Stage(const std::string &n) : name(n), t0(std::chrono::steady_clock::now()) {}
    ~Stage() { stats[name].name = name; stats[name].seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
};

static Spinor make_spinor(const MultiResolutionAnalysis<3> &mra) {
    Spinor s;
    for (auto &t : s) t = std::make_unique<Tree>(mra);
    return s;
}
static long sizeKB(const Spinor &s) { long n = 0; for (auto &t : s) n += t->getSizeNodes(); return n; }
static int nodes(const Spinor &s) { int n = 0; for (auto &t : s) n += t->getNNodes(); return n; }
static bool live(const Tree &t) { return t.getSquareNorm() > 0.0; }
static double sq_norm(const Spinor &s) { double x = 0; for (auto &t : s) x += live(*t) ? t->getSquareNorm() : 0.0; return x; }
static void scale(Spinor &s, ComplexDouble c) { for (auto &t : s) if (live(*t)) t->rescale(c); }
static ComplexDouble dotS(Spinor &a, Spinor &b) { ComplexDouble r = 0; for (int j = 0; j < 4; j++) if (live(*a[j]) and live(*b[j])) r += dot(*a[j], *b[j]); return r; }

// out = sum_i c_i * t_i   (new grid each time)
static void lincomb(double prec, Tree &out, std::vector<std::pair<ComplexDouble, Tree *>> terms) {
    FunctionTreeVector<3, ComplexDouble> v;
    for (auto &p : terms) if (live(*p.second)) v.push_back({p.first, p.second});
    if (v.empty()) return; // result stays empty (zero)
    add(prec, out, v);
}

// grad[k][j] = d/dx_k of component j
static void gradient4(Spinor &in, ABGVOperator<3> &D, std::array<Spinor, 3> &g, const MultiResolutionAnalysis<3> &mra) {
    Stage st("derivative");
    for (int k = 0; k < 3; k++) {
        g[k] = make_spinor(mra);
        for (int j = 0; j < 4; j++) if (live(*in[j])) apply(*g[k][j], D, *in[j], k);
    }
}

// out = (h0 + shiftE) in, with h0 = c alpha.p + beta M, p = -i grad (Dirac rep). g = gradient of in.
static void apply_h0_plus(double prec, Spinor &out, Spinor &in, std::array<Spinor, 3> &g, double M, double c, double shiftE) {
    Stage st("add");
    // sigma.p psi_S rows: (p_z s0 + (p_x - i p_y) s1,  (p_x + i p_y) s0 - p_z s1), p_k = -i d_k
    auto sp = [&](int row, int off, std::vector<std::pair<ComplexDouble, Tree *>> &t, double fac) {
        // off=2 -> apply to lower (S) comps for upper row, off=0 -> apply to upper comps for lower row
        Tree *a0 = g[0][off].get(), *a1 = g[0][off + 1].get();
        Tree *b0 = g[1][off].get(), *b1 = g[1][off + 1].get();
        Tree *z0 = g[2][off].get(), *z1 = g[2][off + 1].get();
        const ComplexDouble mi = -I_C * fac;
        if (row == 0) {
            t.push_back({mi, z0});
            t.push_back({mi, a1});
            t.push_back({mi * (-I_C), b1});
        } else {
            t.push_back({mi, a0});
            t.push_back({mi * I_C, b0});
            t.push_back({-mi, z1});
        }
    };
    for (int j = 0; j < 4; j++) {
        std::vector<std::pair<ComplexDouble, Tree *>> t;
        if (j < 2) {
            t.push_back({M + shiftE, in[j].get()});
            sp(j, 2, t, c);
        } else {
            t.push_back({-M + shiftE, in[j].get()});
            sp(j - 2, 0, t, c);
        }
        lincomb(prec, *out[j], t);
    }
}

int main(int argc, char **argv) {
    bench::init_logging();
    const double Z = (argc > 1) ? std::atof(argv[1]) : 1.0;
    const double prec = (argc > 2) ? std::atof(argv[2]) : 1.0e-4;
    const int k = (argc > 3) ? std::atoi(argv[3]) : 7;
    const double c = 137.035999084, M = c * c;
    Printer::init(0);

    BoundingBox<3> box(-4, {-1, -1, -1}, {2, 2, 2}); // [-16,16]^3
    InterpolatingBasis basis(k);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    ABGVOperator<3> D(mra, 0.0, 0.0);

    // Smoothed Coulomb potential (MRChem form)
    auto V_fn = [Z, prec](const Coord<3> &r) -> ComplexDouble {
        double rr = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        return bench::nuc_potential(Z, prec, rr);
    };
    Tree V(mra);
    { Stage st("project"); project<3, ComplexDouble>(prec, V, V_fn); }

    Spinor phi = make_spinor(mra);
    auto g0 = [Z](const Coord<3> &r) -> ComplexDouble { return std::exp(-Z * std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])); };
    { Stage st("project"); project<3, ComplexDouble>(prec, *phi[0], g0); }
        phi[0]->rescale(1.0 / std::sqrt(phi[0]->getSquareNorm()));

    double eps = -0.5 * Z * Z, eps_old = 1e9;
    const int maxit = std::getenv("MAXIT") ? std::atoi(std::getenv("MAXIT")) : 40;
    int iters = 0;
    bool conv = false;
    for (int it = 0; it < maxit; it++) {
        auto t_it = std::chrono::steady_clock::now();
        // mu^2 = -eps(2M+eps)/c^2
        double mu = std::sqrt(-eps * (2.0 * M + eps)) / c;
        HelmholtzOperator H(mra, mu, prec);
        // V phi, then G * (V phi)
        Spinor g = make_spinor(mra);
        {
            for (int j = 0; j < 4; j++) {
                Tree Vphi(mra);
                { Stage st("product"); if (live(*phi[j])) multiply(prec, Vphi, ComplexDouble(1.0, 0.0), V, *phi[j]); }
                { Stage st("helmholtz"); if (live(Vphi)) apply(prec, *g[j], H, Vphi); }
                if (live(*g[j])) g[j]->rescale(1.0 / (4.0 * M_PI)); // MRCPP kernel is exp(-mu r)/r
            }
        }
        std::array<Spinor, 3> dg;
        gradient4(g, D, dg, mra);
        Spinor new_phi = make_spinor(mra);
        apply_h0_plus(prec, new_phi, g, dg, M, c, M + eps);
        scale(new_phi, -1.0 / (c * c));
        // normalise
        double n2 = sq_norm(new_phi);
        scale(new_phi, 1.0 / std::sqrt(n2));
        { Stage st("crop"); for (auto &t : new_phi) if (live(*t)) t->crop(prec, 1.0, false); }
        phi = std::move(new_phi);

        // Rayleigh quotient eps = <phi|h0 + V|phi> - M
        std::array<Spinor, 3> dphi;
        gradient4(phi, D, dphi, mra);
        Spinor hphi = make_spinor(mra);
        apply_h0_plus(prec, hphi, phi, dphi, M, c, 0.0);
        ComplexDouble e = dotS(phi, hphi);
        for (int j = 0; j < 4; j++) {
            Tree Vphi(mra);
            if (live(*phi[j])) multiply(prec, Vphi, ComplexDouble(1.0, 0.0), V, *phi[j]);
            if (live(Vphi) and live(*phi[j])) e += dot(*phi[j], Vphi);
        }
        eps_old = eps;
        eps = e.real() / sq_norm(phi) - M;
        iters = it + 1;
        std::printf("it %2d  eps = %.10f  d = %.2e  Im = %.1e  nodes = %d\n", it, eps, eps - eps_old, e.imag(), nodes(phi));
        { struct rusage ru; getrusage(RUSAGE_SELF, &ru); std::printf("ITER %d  wall %.2f s  peakRSS %.0f MB\n", it, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_it).count(), ru.ru_maxrss / 1048576.0); std::fflush(stdout); }
        { static int ok_cnt = 0; ok_cnt = (std::abs(eps - eps_old) < 0.01 * prec * std::abs(eps)) ? ok_cnt + 1 : 0; if (ok_cnt >= 2 and it > 2) { conv = true; break; } } // two consecutive small steps
    }
    double ref = bench::dirac_1s_shifted(Z, c);
    std::printf("RESULT Z=%g prec=%g k=%d  eps=%.10f  analytic=%.10f  err=%.2e  err/prec=%.2f  nodes=%d  sizeKB=%ld\n", Z, prec, k, eps, ref, std::abs(eps - ref), std::abs(eps - ref) / prec, nodes(phi), sizeKB(phi));
    for (auto &kv : stats) std::printf("STAGE %-10s %8.3f s\n", kv.first.c_str(), kv.second.seconds);
    bench::write_row_4t("hlike", "b0_hlike", Z, prec, k, iters, eps, eps, nodes(phi), (long)sizeKB(phi), conv ? "ok" : "fail", conv ? "" : "maxit");
    return 0;
}
