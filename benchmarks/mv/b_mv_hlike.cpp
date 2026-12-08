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

// Single multivector tree baseline: ONE FunctionTree<3, Biquaternion> holds the whole Dirac-Hestenes spinor
// (a node coefficient is one multivector, 8 doubles). Same first-order iteration as b0_hlike / b_sta_hlike:
//     h0 Psi = M g0 Psi g0 - c sum_k g0k (d_k Psi) B ;  Psi <- -c^-2 (h0 + E) G_mu * (V Psi)
// Signed permutations (from src/mv/algebra.h) are applied to the coefficient arrays of the tree nodes in place.

#include "SpinorOps.h"

#include "core/InterpolatingBasis.h"
#include "functions/AnalyticFunction.h"
#include "mv/Multivector.h"
#include "operators/ABGVOperator.h"
#include "operators/HelmholtzOperator.h"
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

int main(int argc, char **argv) {
    const double Z = (argc > 1) ? std::atof(argv[1]) : 1.0;
    const double prec = (argc > 2) ? std::atof(argv[2]) : 1.0e-4;
    const int k = (argc > 3) ? std::atoi(argv[3]) : 7;
    const double c = 137.035999084, M = c * c;
    Printer::init(0);

    BoundingBox<3> box(-4, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(k);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    ABGVOperator<3> D(mra, 0.0, 0.0);

    auto V_fn = [Z, prec](const Coord<3> &r) -> BQ {
        double rr = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        return BQ(bench::nuc_potential(Z, prec, rr));
    };
    FunctionTree<3, double> V(mra); // the potential is a real field: a real tree (1/N of the memory, N instead of N*N multiplications)
    { Stage st("project"); AnalyticFunction<3, double> f([&](const Coord<3> &r) { return V_fn(r)[0]; }); project<3, double>(prec, V, f); }

    Tree psi(mra);
    {
        Stage st("project");
        AnalyticFunction<3, BQ> f([Z](const Coord<3> &r) { return BQ(std::exp(-Z * std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]))); });
        project<3, BQ>(prec, psi, f);
        psi.rescale(BQ(1.0 / std::sqrt(psi.getSquareNorm())));
    }

    double eps = -0.5 * Z * Z, eps_old = 1e9;
    const int maxit = std::getenv("MAXIT") ? std::atoi(std::getenv("MAXIT")) : 40;
    int iters = 0;
    bool conv = false;
    for (int it = 0; it < maxit; it++) {
        auto t_it = std::chrono::steady_clock::now();
        double mu = std::sqrt(-eps * (2.0 * M + eps)) / c;
        HelmholtzOperator H(mra, mu, prec);
        Tree Vpsi(mra), g(mra);
        { Stage st("product"); multiply_real(prec, Vpsi, V, psi); }
        { Stage st("helmholtz"); apply(prec, g, H, Vpsi); g.rescale(BQ(1.0 / (4.0 * M_PI))); }
        std::array<std::unique_ptr<Tree>, 3> dg;
        { Stage st("derivative"); for (int d = 0; d < 3; d++) { dg[d] = std::make_unique<Tree>(mra); apply(*dg[d], D, g, d); } }
        Tree np(mra);
        apply_h0_plus(prec, np, g, dg, M, c, M + eps);
        np.rescale(BQ(-1.0 / (c * c)));
        np.rescale(BQ(1.0 / std::sqrt(np.getSquareNorm())));
        { Stage st("crop"); np.crop(prec, 1.0, false); }
        psi.clear();
        copy_grid(psi, np); copy_func(psi, np);

        // Rayleigh quotient <psi|h0 psi> + <psi|V psi>   (scalar part of the multivector inner product)
        std::array<std::unique_ptr<Tree>, 3> dp;
        { Stage st("derivative"); for (int d = 0; d < 3; d++) { dp[d] = std::make_unique<Tree>(mra); apply(*dp[d], D, psi, d); } }
        Tree hpsi(mra), Vp(mra);
        apply_h0_plus(prec, hpsi, psi, dp, M, c, 0.0);
        multiply_real(prec, Vp, V, psi);
        double e = dot(psi, hpsi)[0] + dot(psi, Vp)[0];
        eps_old = eps;
        eps = e / psi.getSquareNorm() - M;
        iters = it + 1;
        std::printf("it %2d  eps = %.10f  d = %.2e  nodes = %d\n", it, eps, eps - eps_old, psi.getNNodes());
        { struct rusage ru; getrusage(RUSAGE_SELF, &ru); std::printf("ITER %d  wall %.2f s  peakRSS %.0f MB\n", it, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_it).count(), ru.ru_maxrss / 1048576.0); std::fflush(stdout); }
        { static int ok_cnt = 0; ok_cnt = (std::abs(eps - eps_old) < 0.01 * prec * std::abs(eps)) ? ok_cnt + 1 : 0; if (ok_cnt >= 2 and it > 2) { conv = true; break; } } // two consecutive small steps
    }
    double ref = bench::dirac_1s_shifted(Z, c);
    std::printf("RESULT MVTREE Z=%g prec=%g k=%d  eps=%.10f  analytic=%.10f  err=%.2e  rel/prec=%.2f  nodes=%d  sizeKB=%d\n", Z, prec, k, eps, ref, std::abs(eps - ref), std::abs(eps - ref) / std::abs(ref) / prec, psi.getNNodes(), psi.getSizeNodes());
    for (auto &kv : stage_time) std::printf("STAGE %-10s %8.3f s\n", kv.first.c_str(), kv.second);
    bench::write_row("hlike", "1bq", Z, prec, k, iters, eps, 0.0, psi.getNNodes(), (long)psi.getSizeNodes(), conv ? "ok" : "fail", conv ? "" : "maxit");
    return 0;
}
