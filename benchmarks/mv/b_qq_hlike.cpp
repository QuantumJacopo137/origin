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

// Two-quaternion baseline (quaternionic_theory.md): Q = (qL, qS), each a FunctionTree<3, Quaternion> (4 real channels).
//     H0 Q = (M qL + c D qS, c D qL - M qS),  D q = sum_a e_a d_a q (left mult by quaternion units, no right i)
//     Q <- -c^-2 (H0 + E) G_mu * (V Q)
// Compared with b_mv_hlike (one 8-channel tree) and b0_hlike (4 complex trees): time per iteration and memory.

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
using Q = mv::Quaternion;
using Alg = mv::Even30;
constexpr int N = Alg::N;
using Tree = FunctionTree<3, Q>;

static std::map<std::string, double> stage_time;
struct Stage {
    std::string name;
    std::chrono::steady_clock::time_point t0;
    explicit Stage(const std::string &n) : name(n), t0(std::chrono::steady_clock::now()) {}
    ~Stage() { double d = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); stage_time[name] += d; std::fprintf(stderr, "  [stage %s %.2f s]\n", name.c_str(), d); }
};

static void perm_tree(Tree &in, Tree &out, const mv::SignedPerm<N> &P) {
    copy_grid(out, in); // copy_func alone does NOT refine (prec < 0): it needs the grid first
    copy_func(out, in);
    TreeIterator<3, Q> it(out);
    it.setReturnGenNodes(false);
    while (it.next()) {
        MWNode<3, Q> &node = it.getNode();
        if (not node.hasCoefs()) continue;
        Q *c = node.getCoefs();
        for (int j = 0; j < node.getNCoefs(); j++) {
            Q r;
            for (int i = 0; i < N; i++) r[P.idx[i]] = P.sign[i] * c[j][i];
            c[j] = r;
        }
    }
}

static void lincomb(double prec, Tree &out, const std::vector<std::pair<double, Tree *>> &terms) {
    FunctionTreeVector<3, Q> v;
    for (auto &t : terms) v.push_back({Q(t.first), t.second});
    add(prec, out, v);
}

// out = (a * g) + c * D h, with D h = sum_a e_a d_a h ; dh[k] = d_k h. Quaternion units: e_x = -e12, e_y = -e13, e_z = -e23 (blades 0b011, 0b101, 0b110)
static void apply_row(double prec, Tree &out, double a, Tree &g, double c, std::array<std::unique_ptr<Tree>, 3> &dh) {
    constexpr std::array<unsigned, 3> unit = {0b011, 0b101, 0b110};
    std::vector<std::unique_ptr<Tree>> keep;
    std::vector<std::pair<double, Tree *>> terms = {{a, &g}};
    for (int k = 0; k < 3; k++) {
        keep.push_back(std::make_unique<Tree>(g.getMRA()));
        perm_tree(*dh[k], *keep.back(), mv::left_mult<Alg>(unit[k], -1));
        terms.push_back({c, keep.back().get()});
    }
    lincomb(prec, out, terms);
}

static void derivs(Tree &in, ABGVOperator<3> &D, std::array<std::unique_ptr<Tree>, 3> &d) {
    Stage st("derivative");
    for (int k = 0; k < 3; k++) { d[k] = std::make_unique<Tree>(in.getMRA()); apply(*d[k], D, in, k); }
}

// (H0 + shiftE) applied to (gL, gS)
static void apply_h0_plus(double prec, Tree &oL, Tree &oS, Tree &gL, Tree &gS, ABGVOperator<3> &D, double M, double c, double shiftE) {
    std::array<std::unique_ptr<Tree>, 3> dL, dS;
    derivs(gL, D, dL);
    derivs(gS, D, dS);
    Stage st("h0");
    apply_row(prec, oL, M + shiftE, gL, c, dS);
    apply_row(prec, oS, shiftE - M, gS, c, dL);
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

    auto V_fn = [Z, prec](const Coord<3> &r) -> Q {
        double rr = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        return Q(bench::nuc_potential(Z, prec, rr));
    };
    FunctionTree<3, double> V(mra); // the potential is a real field: a real tree (1/N of the memory, N instead of N*N multiplications)
    { Stage st("project"); AnalyticFunction<3, double> f([&](const Coord<3> &r) { return V_fn(r)[0]; }); project<3, double>(prec, V, f); }

    Tree pL(mra), pS(mra);
    {
        Stage st("project");
        AnalyticFunction<3, Q> f([Z](const Coord<3> &r) { return Q(std::exp(-Z * std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]))); });
        project<3, Q>(prec, pL, f);
        pL.rescale(Q(1.0 / std::sqrt(pL.getSquareNorm())));
    }
    // kinetic-balance start: qS = D qL / (2c)
    { std::array<std::unique_ptr<Tree>, 3> d0; derivs(pL, D, d0); apply_row(prec, pS, 0.0, pL, 1.0 / (2.0 * c), d0); }

    std::fprintf(stderr, "init nodes: V %d pL %d (norm %.6f) pS %d (norm %.3e)\n", V.getNNodes(), pL.getNNodes(), pL.getSquareNorm(), pS.getNNodes(), pS.getSquareNorm());
    double eps = -0.5 * Z * Z, eps_old = 1e9;
    const int maxit = std::getenv("MAXIT") ? std::atoi(std::getenv("MAXIT")) : 40;
    int nn = 0, sz = 0;
    int iters = 0;
    bool conv = false;
    for (int it = 0; it < maxit; it++) {
        auto t_it = std::chrono::steady_clock::now();
        double mu = std::sqrt(-eps * (2.0 * M + eps)) / c;
        HelmholtzOperator H(mra, mu, prec);
        Tree VL(mra), VS(mra), gL(mra), gS(mra);
        { Stage st("product"); multiply_real(prec, VL, V, pL); if (pS.getSquareNorm() > 0.0) multiply_real(prec, VS, V, pS); }
        { Stage st("helmholtz"); apply(prec, gL, H, VL); gL.rescale(Q(1.0 / (4.0 * M_PI)));
          if (VS.getSquareNorm() > 0.0) { apply(prec, gS, H, VS); gS.rescale(Q(1.0 / (4.0 * M_PI))); } }
        Tree nL(mra), nS(mra);
        std::fprintf(stderr, "VL %d VS %d gL %d gS %d\n", VL.getNNodes(), VS.getNNodes(), gL.getNNodes(), gS.getNNodes());
        apply_h0_plus(prec, nL, nS, gL, gS, D, M, c, M + eps);
        std::fprintf(stderr, "nL %d (%.3e) nS %d (%.3e)\n", nL.getNNodes(), nL.getSquareNorm(), nS.getNNodes(), nS.getSquareNorm());
        double nrm = std::sqrt(nL.getSquareNorm() + nS.getSquareNorm());
        nL.rescale(Q(1.0 / nrm)); nS.rescale(Q(1.0 / nrm));
        { Stage st("crop"); if (not std::getenv("NOCROP")) { nL.crop(prec, 1.0, false); nS.crop(prec, 1.0, false); } }
        pL.clear(); pS.clear();
        copy_grid(pL, nL); copy_func(pL, nL); copy_grid(pS, nS); copy_func(pS, nS);
        double n2 = pL.getSquareNorm() + pS.getSquareNorm();

        std::array<std::unique_ptr<Tree>, 3> dL, dS;
        derivs(pL, D, dL); derivs(pS, D, dS);
        Tree hL(mra), hS(mra), vL(mra), vS(mra);
        apply_row(prec, hL, M, pL, c, dS);
        apply_row(prec, hS, -M, pS, c, dL);
        multiply_real(prec, vL, V, pL); multiply_real(prec, vS, V, pS);
        double e = dot(pL, hL)[0] + dot(pS, hS)[0] + dot(pL, vL)[0] + dot(pS, vS)[0];
        eps_old = eps;
        eps = e / n2 - M;
        nn = pL.getNNodes() + pS.getNNodes();
        sz = pL.getSizeNodes() + pS.getSizeNodes();
        iters = it + 1;
        std::printf("it %2d  eps = %.10f  d = %.2e  nodes = %d\n", it, eps, eps - eps_old, nn);
        { struct rusage ru; getrusage(RUSAGE_SELF, &ru); std::printf("ITER %d  wall %.2f s  peakRSS %.0f MB\n", it, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_it).count(), ru.ru_maxrss / 1048576.0); std::fflush(stdout); }
        { static int ok_cnt = 0; ok_cnt = (std::abs(eps - eps_old) < 0.01 * prec * std::abs(eps)) ? ok_cnt + 1 : 0; if (ok_cnt >= 2 and it > 2) { conv = true; break; } } // two consecutive small steps
    }
    double ref = bench::dirac_1s_shifted(Z, c);
    std::printf("RESULT QQ Z=%g prec=%g k=%d  eps=%.10f  analytic=%.10f  err=%.2e  rel/prec=%.2f  nodes=%d  sizeKB=%d\n", Z, prec, k, eps, ref, std::abs(eps - ref), std::abs(eps - ref) / std::abs(ref) / prec, nn, sz);
    for (auto &kv : stage_time) std::printf("STAGE %-10s %8.3f s\n", kv.first.c_str(), kv.second);
    bench::write_row("hlike", "2q", Z, prec, k, iters, eps, 0.0, nn, (long)sz, conv ? "ok" : "fail", conv ? "" : "maxit");
    return 0;
}
