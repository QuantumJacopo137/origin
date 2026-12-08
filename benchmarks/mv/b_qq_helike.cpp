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

    FunctionTree<3, double> V(mra);
    { Stage st("project"); AnalyticFunction<3, double> f([&](const Coord<3> &r) { return bench::nuc_potential(Z, prec, std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])); }); project<3, double>(prec, V, f); }

    // Closed-shell Kramers pair: one quaternion orbital (pL, pS). The exchange with the partner vanishes (self pair), so S = (V + J[rho_a]) q.
    Tree pL(mra), pS(mra);
    {
        Stage st("project");
        const double zeff = Z - 0.3;
        AnalyticFunction<3, Q> f([zeff](const Coord<3> &r) { return Q(std::exp(-zeff * std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]))); });
        project<3, Q>(prec, pL, f);
        pL.rescale(Q(1.0 / std::sqrt(pL.getSquareNorm())));
    }
    { std::array<std::unique_ptr<Tree>, 3> d0; derivs(pL, D, d0); apply_row(prec, pS, 0.0, pL, 1.0 / (2.0 * c), d0); }
    { double nn0 = std::sqrt(pL.getSquareNorm() + pS.getSquareNorm()); pL.rescale(Q(1.0 / nn0)); pS.rescale(Q(1.0 / nn0)); }

    constexpr auto conjP = [] { mv::SignedPerm<N> P; for (int i = 0; i < N; i++) { Q e; e[i] = 1.0; P.idx[i] = i; P.sign[i] = static_cast<int>(mv::conj(e)[i]); } return P; }();
    double eps = -0.5 * Z * Z + 0.3 * Z, eps_old = 1e9, etot = 0.0;
    int iters = 0, nn = 0, sz = 0;
    bool conv = false;
    for (int it = 0; it < maxit; it++) {
        auto t_it = std::chrono::steady_clock::now();
        // density rho = q^dagger q (scalar part) and its Coulomb potential J
        Tree dL(mra), dS(mra), XL(mra), XS(mra), X(mra), J(mra);
        {
            Stage st("density");
            perm_tree(pL, dL, conjP);
            perm_tree(pS, dS, conjP);
            multiply(prec, XL, Q(1.0), dL, pL);
            multiply(prec, XS, Q(1.0), dS, pS);
            lincomb(prec, X, {{1.0, &XL}, {1.0, &XS}});
        }
        { Stage st("poisson"); apply(prec, J, Pois, X); }

        // S = (V + J) q
        Tree SL(mra), SS(mra), VL(mra), VS(mra), JL(mra), JS(mra);
        {
            Stage st("product");
            multiply_real(prec, VL, V, pL);
            multiply_real(prec, VS, V, pS);
            multiply(prec, JL, Q(1.0), J, pL);
            multiply(prec, JS, Q(1.0), J, pS);
            lincomb(prec, SL, {{1.0, &VL}, {1.0, &JL}});
            lincomb(prec, SS, {{1.0, &VS}, {1.0, &JS}});
        }

        // energies: eps = <q|h0 q> + <q|S>,  <J> = <q|J q>
        std::array<std::unique_ptr<Tree>, 3> dpL, dpS;
        derivs(pL, D, dpL);
        derivs(pS, D, dpS);
        Tree hL(mra), hS(mra);
        apply_row(prec, hL, M, pL, c, dpS);
        apply_row(prec, hS, -M, pS, c, dpL);
        double n2 = pL.getSquareNorm() + pS.getSquareNorm();
        double e_h0 = dot(pL, hL)[0] + dot(pS, hS)[0];
        double e_S = dot(pL, SL)[0] + dot(pS, SS)[0];
        double jk = (dot(pL, JL)[0] + dot(pS, JS)[0]) / n2;
        eps_old = eps;
        eps = (e_h0 + e_S) / n2 - M;
        etot = 2.0 * eps - jk;

        // update: q <- -c^-2 (h0 + E) G * S
        double mu = std::sqrt(-eps * (2.0 * M + eps)) / c;
        HelmholtzOperator H(mra, mu, prec);
        Tree gL(mra), gS(mra);
        { Stage st("helmholtz"); apply(prec, gL, H, SL); gL.rescale(Q(1.0 / (4.0 * M_PI))); apply(prec, gS, H, SS); gS.rescale(Q(1.0 / (4.0 * M_PI))); }
        Tree nL(mra), nS(mra);
        apply_h0_plus(prec, nL, nS, gL, gS, D, M, c, M + eps);
        nL.rescale(Q(-1.0 / (c * c))); nS.rescale(Q(-1.0 / (c * c)));
        double nrm = std::sqrt(nL.getSquareNorm() + nS.getSquareNorm());
        nL.rescale(Q(1.0 / nrm)); nS.rescale(Q(1.0 / nrm));
        { Stage st("crop"); nL.crop(prec, 1.0, false); nS.crop(prec, 1.0, false); }
        pL.clear(); pS.clear();
        copy_grid(pL, nL); copy_func(pL, nL); copy_grid(pS, nS); copy_func(pS, nS);
        nn = pL.getNNodes() + pS.getNNodes();
        sz = pL.getSizeNodes() + pS.getSizeNodes();
        iters = it + 1;
        std::printf("it %2d  eps = %.8f  <J> = %.8f  Etot = %.8f  d_eps = %.2e  nodes = %d\n", it, eps, jk, etot, eps - eps_old, nn);
        { struct rusage ru; getrusage(RUSAGE_SELF, &ru); std::printf("ITER %d  wall %.2f s  peakRSS %.0f MB\n", it, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_it).count(), ru.ru_maxrss / 1048576.0); std::fflush(stdout); }
        { static int ok_cnt = 0; ok_cnt = (std::abs(eps - eps_old) < 0.01 * prec * std::abs(eps)) ? ok_cnt + 1 : 0; if (ok_cnt >= 2 and it > 2) { conv = true; break; } } // two consecutive small steps
    }
    std::printf("RESULT QQ-He Z=%g prec=%g k=%d  eps=%.8f  Etot(shifted)=%.8f  nodes=%d  sizeKB=%d\n", Z, prec, k, eps, etot, nn, sz);
    for (auto &kv : stage_time) std::printf("STAGE %-10s %8.3f s\n", kv.first.c_str(), kv.second);
    bench::write_row("helike", "2q", Z, prec, k, iters, eps, etot, nn, (long)sz, conv ? "ok" : "fail", conv ? "" : "maxit");
    return 0;
}
