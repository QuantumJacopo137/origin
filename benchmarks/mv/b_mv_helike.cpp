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

int main(int argc, char **argv) {
    const double Z = (argc > 1) ? std::atof(argv[1]) : 2.0;
    const double prec = (argc > 2) ? std::atof(argv[2]) : 1.0e-4;
    const int k = (argc > 3) ? std::atoi(argv[3]) : 7;
    const int maxit = (argc > 4) ? std::atoi(argv[4]) : 30;
    const double c = 137.035999084, M = c * c;
    Printer::init(0);

    BoundingBox<3> box(-4, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(k);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    ABGVOperator<3> D(mra, 0.0, 0.0);
    PoissonOperator Pois(mra, prec);

    auto V_fn = [Z, prec](const Coord<3> &r) -> BQ {
        double rr = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        return BQ(bench::nuc_potential(Z, prec, rr));
    };
    Tree V(mra);
    { AnalyticFunction<3, BQ> f(V_fn); project<3, BQ>(prec, V, f); }

    // tables from the algebra layer
    constexpr auto Bperm = mv::right_mult<Alg>(0b0110, -1);   // x B, B = g2 g1 = -g12
    constexpr auto Tperm = mv::sandwich<Alg>(0b0001, 0b1011); // time reversal T x = g0 x g0 g1 g3
    constexpr auto mass = mv::sandwich<Alg>(0b0001, 0b0001);
    mv::SignedPerm<N> Cj; // Hermitian conjugate as a signed permutation (identity indices)
    for (int i = 0; i < N; i++) {
        BQ e; e[i] = 1.0;
        BQ cj = mv::conj(e);
        Cj.idx[i] = i; Cj.sign[i] = static_cast<int>(cj[i]);
    }
    int i0 = -1; for (int i = 0; i < N; i++) if (Bperm.idx[i] == 0) i0 = i; // (X B)_0 = Bperm.sign[i0] * X[i0]
    const int iB = 4; // channel of g12 (0b0110) in the Even13 order (1,g01,g02,g03,g12,g13,g23,I)

    Tree a(mra);
    {
        const double zeff = Z - 0.3;
        AnalyticFunction<3, BQ> f([zeff](const Coord<3> &r) { return BQ(std::exp(-zeff * std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]))); });
        project<3, BQ>(prec, a, f);
        a.rescale(BQ(1.0 / std::sqrt(a.getSquareNorm())));
    }
    double eps = -0.5 * Z * Z + 0.3 * Z, eps_old = 1e9, etot = 0;
    int iters = 0;
    bool conv = false;
    for (int it = 0; it < maxit; it++) {
        auto t_it = std::chrono::steady_clock::now();
        // The Kramers self-pair transition density P_B((T a)^dagger a) is identically zero (optimization plan, B1), so by default
        // the transition density, its Poisson solve and the exchange product are skipped. KEEPX=1 keeps them (reference run).
        const bool keepx = std::getenv("KEEPX") != nullptr;
        Tree b(mra), bd(mra);
        if (keepx) {
            perm_tree(a, b, Tperm);   // Kramers partner
            perm_tree(b, bd, Cj);     // b^dagger
        }

        // density rho = <a^dagger a>_0 and its potential J (scalar channel only)
        Tree ad(mra), X(mra), Jb(mra);
        {
            Stage st("density");
            perm_tree(a, ad, Cj);
            multiply(prec, X, BQ(1.0), ad, a);
            keep_channels(X, {0});
        }
        {
            Stage st("poisson");
            FunctionTree<3, double> xr(mra), jr(mra);
            chantree::to_real(X, xr, 0);
            apply(prec, jr, Pois, xr);
            chantree::from_real(jr, Jb, 0);
        }

        // transition density t = P_B(b^dagger a): channels 1 and g12
        Tree T(mra), CT(mra);
        if (keepx) {
            Stage st("transition");
            multiply(prec, T, BQ(1.0), bd, a);
            // P_B(X) = <X>_0 - <X B>_0 B, B = -g12  ->  g12 coefficient = +<X B>_0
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
        if (keepx) { Stage st("poisson"); apply(prec, CT, Pois, T); std::fprintf(stderr, "|t|^2 = %.3e  |CT|^2 = %.3e\n", T.getSquareNorm(), CT.getSquareNorm()); }

        // S = (V + Jb) a - b * C[t]
        Tree VJ(mra), S(mra), Va(mra), bt(mra);
        {
            Stage st("product");
            lincomb(prec, VJ, {{1.0, &V}, {1.0, &Jb}});
            multiply(prec, Va, BQ(1.0), V, a);
            Tree JJa(mra);
            multiply(prec, JJa, BQ(1.0), VJ, a);
            if (keepx) {
                multiply(prec, bt, BQ(1.0), b, CT);
                lincomb(prec, S, {{1.0, &JJa}, {-1.0, &bt}});
            } else {
                lincomb(prec, S, {{1.0, &JJa}});
            }
        }

        // energies: eps = <a|h0 a> + <a|S>,  <J-K> = <a|S> - <a|V a>
        std::array<std::unique_ptr<Tree>, 3> da;
        { Stage st("derivative"); for (int d = 0; d < 3; d++) { da[d] = std::make_unique<Tree>(mra); apply(*da[d], D, a, d); } }
        Tree ha(mra);
        apply_h0_plus(prec, ha, a, da, M, c, 0.0);
        double na = a.getSquareNorm();
        double e_h0 = dot(a, ha)[0], e_S = dot(a, S)[0], e_V = dot(a, Va)[0];
        double e_new = (e_h0 + e_S) / na - M;
        double jk = (e_S - e_V) / na;
        etot = 2.0 * e_new - jk;
        eps_old = eps;
        eps = e_new;

        // update: a <- -c^-2 (h0 + E) G * S
        double mu = std::sqrt(-eps * (2.0 * M + eps)) / c;
        HelmholtzOperator H(mra, mu, prec);
        Tree g(mra);
        { Stage st("helmholtz"); apply(prec, g, H, S); g.rescale(BQ(1.0 / (4.0 * M_PI))); }
        std::array<std::unique_ptr<Tree>, 3> dg;
        { Stage st("derivative"); for (int d = 0; d < 3; d++) { dg[d] = std::make_unique<Tree>(mra); apply(*dg[d], D, g, d); } }
        Tree np(mra);
        apply_h0_plus(prec, np, g, dg, M, c, M + eps);
        np.rescale(BQ(-1.0 / (c * c)));
        np.rescale(BQ(1.0 / std::sqrt(np.getSquareNorm())));
        { Stage st("crop"); np.crop(prec, 1.0, false); }
        a.clear();
        copy_grid(a, np);
        copy_func(a, np);
        iters = it + 1;
        std::printf("it %2d  eps = %.8f  <J-K> = %.8f  Etot = %.8f  d_eps = %.2e  nodes = %d\n", it, eps, jk, etot, eps - eps_old, a.getNNodes());
        { struct rusage ru; getrusage(RUSAGE_SELF, &ru); std::printf("ITER %d  wall %.2f s  peakRSS %.0f MB\n", it, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_it).count(), ru.ru_maxrss / 1048576.0); std::fflush(stdout); }
        { static int ok_cnt = 0; ok_cnt = (std::abs(eps - eps_old) < 0.01 * prec * std::abs(eps)) ? ok_cnt + 1 : 0; if (ok_cnt >= 2 and it > 2) { conv = true; break; } } // two consecutive small steps
    }
    std::printf("RESULT MV-He Z=%g prec=%g k=%d  eps=%.8f  Etot(shifted)=%.8f  nodes=%d  sizeKB=%d\n", Z, prec, k, eps, etot, a.getNNodes(), a.getSizeNodes());
    for (auto &kv : stage_time) std::printf("STAGE %-10s %8.3f s\n", kv.first.c_str(), kv.second);
    bench::write_row("helike", "1bq", Z, prec, k, iters, eps, etot, a.getNNodes(), (long)a.getSizeNodes(), conv ? "ok" : "fail", conv ? "" : "maxit");
    return 0;
}
