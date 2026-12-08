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

// He-like (Kramers pair, restricted) on ONE FunctionTree<3,Biquaternion>.
// Single multivector tree baseline: ONE FunctionTree<3, Biquaternion> holds the whole Dirac-Hestenes spinor
// (a node coefficient is one multivector, 8 doubles). Same first-order iteration as b0_hlike / b_sta_hlike:
//     h0 Psi = M g0 Psi g0 - c sum_k g0k (d_k Psi) B ;  Psi <- -c^-2 (h0 + E) G_mu * (V Psi)
// Signed permutations (from src/mv/algebra.h) are applied to the coefficient arrays of the tree nodes in place.

#include "SpinorOps.h"
#include "ChanTree.h"

#include "core/InterpolatingBasis.h"
#include "functions/AnalyticFunction.h"
#include "mv/Multivector.h"
#include "operators/ABGVOperator.h"
#include "operators/HelmholtzOperator.h"
#include "operators/PoissonOperator.h"
#include "trees/FunctionNode.h"
#include "trees/FunctionTree.h"
#include "trees/FunctionTreeVector.h"
#include "trees/MultiResolutionAnalysis.h"
#include "trees/TreeIterator.h"
#include "treebuilders/add.h"
#include "treebuilders/apply.h"
#include "treebuilders/grid.h"
#include "treebuilders/multiply.h"
#include "treebuilders/project.h"
#include "utils/Printer.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sys/resource.h>
#include <map>
#include <memory>

using namespace mrcpp;
using BQ = mv::Biquaternion;
using Alg = mv::Even13;
constexpr int N = Alg::N;
using Tree = FunctionTree<3, BQ>;

static std::map<std::string, double> stage_time;
struct Stage {
    std::string name;
    std::chrono::steady_clock::time_point t0;
    explicit Stage(const std::string &n) : name(n), t0(std::chrono::steady_clock::now()) {}
    ~Stage() { double d = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); stage_time[name] += d; std::fprintf(stderr, "  [stage %s %.2f s]\n", name.c_str(), d); }
};

// out = signed channel permutation of in (same grid): out coefficient = P(in coefficient) at every point of every node
static void perm_tree(Tree &in, Tree &out, const mv::SignedPerm<N> &P) {
    copy_grid(out, in); // copy_func alone does NOT refine (prec < 0): it needs the grid first
    copy_func(out, in);
    TreeIterator<3, BQ> it(out);
    it.setReturnGenNodes(false);
    while (it.next()) {
        MWNode<3, BQ> &node = it.getNode();
        if (not node.hasCoefs()) continue;
        BQ *c = node.getCoefs();
        for (int j = 0; j < node.getNCoefs(); j++) {
            BQ r;
            for (int i = 0; i < N; i++) r[P.idx[i]] = P.sign[i] * c[j][i];
            c[j] = r;
        }
    }
}

static void lincomb(double prec, Tree &out, const std::vector<std::pair<double, Tree *>> &terms) {
    FunctionTreeVector<3, BQ> v;
    for (auto &t : terms) v.push_back({BQ(t.first), t.second});
    add(prec, out, v);
}

// out = (h0 + shiftE) g, dg[k] = d_k g
static void apply_h0_plus(double prec, Tree &out, Tree &g, std::array<std::unique_ptr<Tree>, 3> &dg, double M, double c, double shiftE) {
    Stage st("h0");
    constexpr auto mass = mv::sandwich<Alg>(0b0001, 0b0001);
    constexpr auto B = mv::right_mult<Alg>(0b0110, -1);
    constexpr std::array<unsigned, 3> sigma = {0b0011, 0b0101, 0b1001};
    Tree gm(g.getMRA());
    perm_tree(g, gm, mass);
    std::vector<std::unique_ptr<Tree>> keep;
    std::vector<std::pair<double, Tree *>> terms = {{M, &gm}, {shiftE, &g}};
    for (int k = 0; k < 3; k++) {
        keep.push_back(std::make_unique<Tree>(g.getMRA()));
        perm_tree(*dg[k], *keep.back(), mv::compose(mv::left_mult<Alg>(sigma[k]), B));
        terms.push_back({-c, keep.back().get()});
    }
    lincomb(prec, out, terms);
}


// keep only the listed channels (others set to zero), in place
static void keep_channels(Tree &t, std::initializer_list<int> keep) {
    TreeIterator<3, BQ> it(t);
    it.setReturnGenNodes(false);
    while (it.next()) {
        MWNode<3, BQ> &node = it.getNode();
        if (not node.hasCoefs()) continue;
        BQ *c = node.getCoefs();
        for (int j = 0; j < node.getNCoefs(); j++) {
            BQ r;
            for (int i : keep) r[i] = c[j][i];
            c[j] = r;
        }
    }
    t.calcSquareNorm();
}


// ---------------------------------------------------------------------------------------------------------------------------------
// Be-like closed shell 1s^2 2s^2, 1bq layout: orbital i = ONE FunctionTree<3, Biquaternion> (8 channels); Kramers partner b_i = T a_i (signed permutation).
// "Complex scalars" are the channels (1, g12): the imaginary unit acts by RIGHT multiplication, so spinor * scalar keeps the spinor on the left.
//   S_1 = (V + C1 + 2 C2) a_1 - a_2 C[t(a_2^+ a_1)] - b_2 C[t(b_2^+ a_1)]
//   S_2 = (V + 2 C1 + C2) a_2 - a_1 conj(C[t(a_2^+ a_1)]) + b_1 C[t(b_2^+ a_1)]      with t(X) = P_B(X), b_i^+ a_i = 0 skipped
// (b_1^+ a_2 = -b_2^+ a_1 and a_1^+ a_2 = conj(a_2^+ a_1): two Poisson solves for the off-diagonal pair.)
// Usage: b_mv_lih Z prec k maxit
// ---------------------------------------------------------------------------------------------------------------------------------
static double cpu_now() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_utime.tv_sec + 1e-6 * ru.ru_utime.tv_usec + ru.ru_stime.tv_sec + 1e-6 * ru.ru_stime.tv_usec;
}
static double peak_mb() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss / 1048576.0;
}
static void assign(Tree &dst, Tree &src) {
    dst.clear();
    copy_grid(dst, src);
    copy_func(dst, src);
}
// P_B(X) = <X>_0 - <X B>_0 B in place: keeps channel 0 and the g12 channel (index 4)
static void project_PB(Tree &T, const mv::SignedPerm<N> &Bperm, int i0, int iB) {
    TreeIterator<3, BQ> itn(T);
    itn.setReturnGenNodes(false);
    while (itn.next()) {
        MWNode<3, BQ> &node = itn.getNode();
        if (not node.hasCoefs()) continue;
        BQ *cc = node.getCoefs();
        for (int j = 0; j < node.getNCoefs(); j++) {
            BQ r;
            r[0] = cc[j][0];
            r[iB] = Bperm.sign[i0] * cc[j][i0];
            cc[j] = r;
        }
    }
    T.calcSquareNorm();
}
static void deriv3(Tree &in, ABGVOperator<3> &D, std::array<std::unique_ptr<Tree>, 3> &d) {
    Stage st("derivative");
    for (int k = 0; k < 3; k++) { d[k] = std::make_unique<Tree>(in.getMRA()); apply(*d[k], D, in, k); }
}
// Poisson on the listed channels only (real trees), result put back into a Biquaternion tree
static void pois_ch(double prec, PoissonOperator &P, Tree &in, Tree &out, std::initializer_list<int> chs) {
    for (int c : chs) {
        FunctionTree<3, double> a(in.getMRA()), b(in.getMRA());
        chantree::to_real(in, a, c);
        apply(prec, b, P, a);
        chantree::from_real(b, out, c);
    }
}
static void mul(double prec, Tree &out, Tree &l, Tree &r) { multiply(prec, out, BQ(1.0), l, r); }


// LiH: Li (Z=3) at the origin, H (Z=1) at z = 3.015 bohr; finite Gaussian nuclei. Total E = shifted electronic E + 3/3.015.
static inline double rLi(const mrcpp::Coord<3> &r) { return std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]); }
static inline double rH(const mrcpp::Coord<3> &r) { return std::sqrt(r[0] * r[0] + r[1] * r[1] + (r[2] - 3.015) * (r[2] - 3.015)); }
static inline double nucg(double Z, double r) { const double rms = 2.444 * 1.8897261246e-5; /* Li-7 rms charge radius, assumed; H and others from the table */ const double zeta = (Z > 2.5 && Z < 3.5) ? 1.5 / (rms * rms) : bench::nuclear_zeta(Z); const double sz = std::sqrt(zeta); return (r < 1e-12) ? -Z * 2.0 * sz / std::sqrt(M_PI) : -Z * std::erf(sz * r) / r; }
static inline double lih_pot(const mrcpp::Coord<3> &r) { return nucg(3.0, rLi(r)) + nucg(1.0, rH(r)); }

int main(int argc, char **argv) {
    const double Z = (argc > 1) ? std::atof(argv[1]) : 4.0;
    const double prec = (argc > 2) ? std::atof(argv[2]) : 1.0e-3;
    const int k = (argc > 3) ? std::atoi(argv[3]) : 7;
    const int maxit = (argc > 4) ? std::atoi(argv[4]) : 25;
    const double c = 137.035999084, M = c * c;
    Printer::init(0);

    BoundingBox<3> box(-4, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(k);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    ABGVOperator<3> D(mra, 0.0, 0.0);
    PoissonOperator Pois(mra, prec);

    auto V_fn = [Z, prec](const Coord<3> &r) -> BQ {
        double rr = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        return BQ(lih_pot(r));
    };
    Tree V(mra);
    { AnalyticFunction<3, BQ> f(V_fn); project<3, BQ>(prec, V, f); }

    constexpr auto Bperm = mv::right_mult<Alg>(0b0110, -1);
    constexpr auto Tperm = mv::sandwich<Alg>(0b0001, 0b1011);
    mv::SignedPerm<N> Cj, cB; // Hermitian conjugate; complex conjugation of the (1, g12) scalars (g12 sign flip)
    for (int i = 0; i < N; i++) {
        BQ e; e[i] = 1.0;
        BQ cj = mv::conj(e);
        Cj.idx[i] = i; Cj.sign[i] = static_cast<int>(cj[i]);
        cB.idx[i] = i; cB.sign[i] = (i == 4) ? -1 : 1;
    }
    int i0 = -1; for (int i = 0; i < N; i++) if (Bperm.idx[i] == 0) i0 = i;
    const int iB = 4;

    std::vector<std::unique_ptr<Tree>> o;
    o.push_back(std::make_unique<Tree>(mra));
    o.push_back(std::make_unique<Tree>(mra));
    {
        const double z1 = Z - 0.3, a2 = (Z - 2.05) / 2.0;
        AnalyticFunction<3, BQ> f1([z1](const Coord<3> &r) { return BQ(std::exp(-2.7 * rLi(r))); });
        AnalyticFunction<3, BQ> f2([a2](const Coord<3> &r) { double rr = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]); return BQ((std::exp(-0.7 * rLi(r)) + 0.5 * std::exp(-1.0 * rH(r)))); });
        project<3, BQ>(prec, *o[0], f1);
        project<3, BQ>(prec, *o[1], f2);
    }
    o[0]->rescale(BQ(1.0 / std::sqrt(o[0]->getSquareNorm())));
    {
        const double s = dot(*o[0], *o[1])[0];
        Tree t(mra);
        lincomb(prec, t, {{1.0, o[1].get()}, {-s, o[0].get()}});
        assign(*o[1], t);
        o[1]->rescale(BQ(1.0 / std::sqrt(o[1]->getSquareNorm())));
    }
    std::fprintf(stderr, "start: nodes 1s %d  2s %d  overlap %.2e\n", o[0]->getNNodes(), o[1]->getNNodes(), dot(*o[0], *o[1])[0]);

    double eps[2] = {-4.5, -0.3}, eps_old[2] = {1e9, 1e9}, etot = 0.0, etot_old = 0.0;
    int iters = 0, nn = 0;
    long sz = 0;
    bool conv = false;
    const double cpu_total0 = cpu_now();
    for (int it = 0; it < maxit; it++) {
        auto t_it = std::chrono::steady_clock::now();
        const double cpu0 = cpu_now();
        Tree b1(mra), b2(mra), b2d(mra), a1d(mra), a2d(mra);
        perm_tree(*o[0], b1, Tperm);
        perm_tree(*o[1], b2, Tperm);
        perm_tree(b2, b2d, Cj);
        perm_tree(*o[0], a1d, Cj);
        perm_tree(*o[1], a2d, Cj);

        // Coulomb potentials (scalar channel only)
        Tree C1(mra), C2(mra);
        {
            Stage st("poisson");
            Tree X1(mra), X2(mra);
            mul(prec, X1, a1d, *o[0]); keep_channels(X1, {0});
            mul(prec, X2, a2d, *o[1]); keep_channels(X2, {0});
            pois_ch(prec, Pois, X1, C1, {0});
            pois_ch(prec, Pois, X2, C2, {0});
        }
        // off-diagonal transition potentials, P_B part only
        Tree Cta(mra), Ctb(mra), Ctac(mra);
        {
            Stage st("poisson");
            Tree Xa(mra), Xb(mra);
            mul(prec, Xa, a2d, *o[0]); project_PB(Xa, Bperm, i0, iB);
            mul(prec, Xb, b2d, *o[0]); project_PB(Xb, Bperm, i0, iB);
            pois_ch(prec, Pois, Xa, Cta, {0, iB});
            pois_ch(prec, Pois, Xb, Ctb, {0, iB});
            perm_tree(Cta, Ctac, cB);
        }
        Tree W1(mra), W2(mra);
        { Stage st("fockpot"); lincomb(prec, W1, {{1.0, &C1}, {2.0, &C2}}); lincomb(prec, W2, {{2.0, &C1}, {1.0, &C2}}); }
        C1.clear(); C2.clear();

        // Wk_i = (2J - K) a_i ; S_i = V a_i + Wk_i ; T_i = h0 a_i + S_i
        std::vector<std::unique_ptr<Tree>> S, T;
        double Wexp = 0.0;
        for (int i = 0; i < 2; i++) {
            S.push_back(std::make_unique<Tree>(mra));
            T.push_back(std::make_unique<Tree>(mra));
            Tree Wk(mra);
            {
                Stage st("exchange");
                Tree p1(mra), p2(mra), p3(mra);
                if (i == 0) {
                    mul(prec, p1, W1, *o[0]);
                    mul(prec, p2, *o[1], Cta);
                    mul(prec, p3, b2, Ctb);
                    lincomb(prec, Wk, {{1.0, &p1}, {-1.0, &p2}, {-1.0, &p3}});
                } else {
                    mul(prec, p1, W2, *o[1]);
                    mul(prec, p2, *o[0], Ctac);
                    mul(prec, p3, b1, Ctb);
                    lincomb(prec, Wk, {{1.0, &p1}, {-1.0, &p2}, {+1.0, &p3}});
                }
            }
            Wexp += dot(*o[i], Wk)[0];
            {
                Stage st("product");
                Tree Va(mra);
                mul(prec, Va, V, *o[i]);
                lincomb(prec, *S[i], {{1.0, &Va}, {1.0, &Wk}});
            }
            {
                std::array<std::unique_ptr<Tree>, 3> da;
                deriv3(*o[i], D, da);
                Tree ha(mra);
                apply_h0_plus(prec, ha, *o[i], da, M, c, 0.0);
                lincomb(prec, *T[i], {{1.0, &ha}, {1.0, S[i].get()}});
            }
        }
        W1.clear(); W2.clear(); Cta.clear(); Ctb.clear(); Ctac.clear();

        double F[2][2];
        for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) F[a][b] = dot(*o[a], *T[b])[0];
        const double F01 = 0.5 * (F[0][1] + F[1][0]);
        const double asym = std::abs(F[0][1] - F[1][0]);
        const double mid = 0.5 * (F[0][0] + F[1][1]), rad = std::sqrt(0.25 * (F[0][0] - F[1][1]) * (F[0][0] - F[1][1]) + F01 * F01);
        const double lam[2] = {mid - rad, mid + rad};
        double v1x = 1.0, v1y = 0.0;
        if (std::abs(F01) > 1e-14) { v1x = F01; v1y = lam[0] - F[0][0]; double n = std::hypot(v1x, v1y); v1x /= n; v1y /= n; if (v1x < 0) { v1x = -v1x; v1y = -v1y; } }
        else if (F[0][0] > F[1][1]) { v1x = 0.0; v1y = 1.0; }
        const double v2x = -v1y, v2y = v1x;
        const double theta = std::atan2(v1y, v1x);
        Tree s0(mra), s1(mra);
        {
            Stage st("rotate");
            lincomb(prec, s0, {{v1x, S[0].get()}, {v1y, S[1].get()}});
            lincomb(prec, s1, {{v2x, S[0].get()}, {v2y, S[1].get()}});
        }
        S.clear(); T.clear();
        eps_old[0] = eps[0]; eps_old[1] = eps[1];
        eps[0] = lam[0] - M; eps[1] = lam[1] - M;
        etot_old = etot;
        etot = 2.0 * (eps[0] + eps[1]) - Wexp;

        Tree *src[2] = {&s0, &s1};
        std::vector<std::unique_ptr<Tree>> nw;
        for (int i = 0; i < 2; i++) {
            const double ee = std::min(eps[i], -0.1); /* safeguard: a positive trial eigenvalue early on must not give a negative mu^2 */
            const double mu = std::sqrt(-ee * (2.0 * M + ee)) / c;
            HelmholtzOperator H(mra, mu, prec);
            Tree g(mra);
            { Stage st("helmholtz"); apply(prec, g, H, *src[i]); g.rescale(BQ(1.0 / (4.0 * M_PI))); }
            std::array<std::unique_ptr<Tree>, 3> dg;
            deriv3(g, D, dg);
            nw.push_back(std::make_unique<Tree>(mra));
            apply_h0_plus(prec, *nw[i], g, dg, M, c, M + ee);
            nw[i]->rescale(BQ(-1.0 / (c * c)));
            nw[i]->rescale(BQ(1.0 / std::sqrt(nw[i]->getSquareNorm())));
            { Stage st("crop"); nw[i]->crop(prec, 1.0, false); }
        }
        {
            Stage st("orthonormalise");
            const double s = dot(*nw[0], *nw[1])[0];
            Tree t(mra);
            lincomb(prec, t, {{1.0, nw[1].get()}, {-s, nw[0].get()}});
            assign(*nw[1], t);
            nw[1]->rescale(BQ(1.0 / std::sqrt(nw[1]->getSquareNorm())));
        }
        assign(*o[0], *nw[0]);
        assign(*o[1], *nw[1]);
        nn = o[0]->getNNodes() + o[1]->getNNodes();
        sz = (long)o[0]->getSizeNodes() + o[1]->getSizeNodes();
        iters = it + 1;
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_it).count(), cpu = cpu_now() - cpu0;
        std::printf("it %2d  eps1s = %.6f  eps2s = %.6f  E = %.6f  dE = %.2e  rot = %.1e (asym %.1e)  nodes = %d (1s %d, 2s %d)\n", it, eps[0], eps[1], etot, etot - etot_old, theta, asym, nn, o[0]->getNNodes(), o[1]->getNNodes());
        std::printf("ITER %d  wall %.1f s  cpu %.1f s  stored %.0f MB  peakRSS %.0f MB\n", it, wall, cpu, sz / 1024.0, peak_mb());
        std::fflush(stdout);
        {
            static int ok_cnt = 0;
            const bool small = std::abs(eps[0] - eps_old[0]) < 0.01 * prec * std::abs(eps[0]) and std::abs(eps[1] - eps_old[1]) < 0.01 * prec * std::abs(eps[1]) and std::abs(etot - etot_old) < 0.01 * prec * std::abs(etot);
            ok_cnt = small ? ok_cnt + 1 : 0;
            if (ok_cnt >= 2 and it > 2) { conv = true; break; }
        }
    }
    std::printf("RESULT MV-LiH Z=%g prec=%g k=%d  eps1s=%.8f eps2s=%.8f Etot(shifted)=%.8f  nodes=%d  sizeKB=%ld  cpu=%.1f s  peakRSS=%.0f MB  %s\n", Z, prec, k, eps[0], eps[1], etot, nn, sz, cpu_now() - cpu_total0, peak_mb(), conv ? "converged" : "NOT converged");
    for (auto &kv : stage_time) std::printf("STAGE %-14s %8.3f s\n", kv.first.c_str(), kv.second);
    bench::write_row("lih", "1bq", Z, prec, k, iters, eps[0], etot, nn, sz, conv ? "ok" : "fail", conv ? "" : "maxit");
    return 0;
}
