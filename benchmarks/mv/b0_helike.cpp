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


#include "operators/PoissonOperator.h"

static ComplexDouble cd(double x) { return ComplexDouble(x, 0.0); }

// out = sum_t coef_t * A_t * B_t over live pairs; conj_first conjugates A (bra)
static void sum_products(double prec, Tree &out, const std::vector<std::tuple<double, Tree *, Tree *>> &terms, bool conj_first) {
    std::vector<std::unique_ptr<Tree>> tmp;
    FunctionTreeVector<3, ComplexDouble> v;
    for (auto &t : terms) {
        Tree *A = std::get<1>(t), *Bt = std::get<2>(t);
        if (not live(*A) or not live(*Bt)) continue;
        tmp.push_back(std::make_unique<Tree>(A->getMRA()));
        multiply(prec, *tmp.back(), cd(std::get<0>(t)), *A, *Bt, -1, false, false, conj_first);
        if (live(*tmp.back())) v.push_back({cd(1.0), tmp.back().get()});
    }
    if (not v.empty()) add(prec, out, v);
}

// out = c * conj(in)
static void conj_copy(double prec, Tree &out, double c, Tree &in) {
    if (not live(in)) return;
    FunctionTreeVector<3, ComplexDouble> v;
    v.push_back({cd(c), &in});
    add(prec, out, v, -1, false, true);
}

// Kramers partner in the Dirac representation: (-phi1*, phi0*, -phi3*, phi2*)
static Spinor kramers(double prec, Spinor &a, const MultiResolutionAnalysis<3> &mra) {
    Spinor b = make_spinor(mra);
    conj_copy(prec, *b[0], -1.0, *a[1]);
    conj_copy(prec, *b[1], +1.0, *a[0]);
    conj_copy(prec, *b[2], -1.0, *a[3]);
    conj_copy(prec, *b[3], +1.0, *a[2]);
    return b;
}

int main(int argc, char **argv) {
    bench::init_logging();
    const double Z = (argc > 1) ? std::atof(argv[1]) : 2.0;
    const double prec = (argc > 2) ? std::atof(argv[2]) : 1.0e-4;
    const int k = (argc > 3) ? std::atoi(argv[3]) : 7;
    const int maxit = (argc > 4) ? std::atoi(argv[4]) : 30;
    const double mix = (argc > 5) ? std::atof(argv[5]) : 1.0;
    const double c = 137.035999084, M = c * c;
    Printer::init(0);

    BoundingBox<3> box(-4, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(k);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    ABGVOperator<3> D(mra, 0.0, 0.0);
    PoissonOperator Pois(mra, prec);

    auto V_fn = [Z, prec](const Coord<3> &r) -> ComplexDouble {
        double rr = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        return bench::nuc_potential(Z, prec, rr);
    };
    Tree V(mra);
    project<3, ComplexDouble>(prec, V, V_fn);

    Spinor a = make_spinor(mra);
    const double zeff = Z - 0.3;
    project<3, ComplexDouble>(prec, *a[0], [zeff](const Coord<3> &r) -> ComplexDouble { return std::exp(-zeff * std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])); });
    { double n2 = sq_norm(a); for (auto &t : a) if (live(*t)) t->rescale(1.0 / std::sqrt(n2)); }

    double eps = -0.5 * Z * Z + 0.3 * Z, etot = 0, eps_old = 1e9;
    int iters = 0;
    bool conv = false;
    for (int it = 0; it < maxit; it++) {
        Spinor b = kramers(prec, a, mra);

        // rho = sum_j conj(a_j) a_j  (C[rho_b] = C[rho_a])
        Tree rho(mra), Jb(mra);
        { Stage st("density"); std::vector<std::tuple<double, Tree *, Tree *>> t; for (int j = 0; j < 4; j++) t.push_back({1.0, a[j].get(), a[j].get()}); sum_products(prec, rho, t, true); }
        { Stage st("poisson"); apply(prec, Jb, Pois, rho); }

        // transition density t = sum_j conj(b_j) a_j (complex scalar), then C[t]
        Tree tr(mra), ct(mra);
        { Stage st("transition"); std::vector<std::tuple<double, Tree *, Tree *>> t; for (int j = 0; j < 4; j++) t.push_back({1.0, b[j].get(), a[j].get()}); sum_products(prec, tr, t, true); }
        { Stage st("poisson"); if (live(tr)) apply(prec, ct, Pois, tr); }

        // S = (V + Jb) a - ct b
        Tree VJ(mra);
        { Stage st("add"); FunctionTreeVector<3, ComplexDouble> v; v.push_back({cd(1.0), &V}); v.push_back({cd(1.0), &Jb}); add(prec, VJ, v); }
        Spinor S = make_spinor(mra), VaS = make_spinor(mra);
        {
            Stage st("product");
            for (int j = 0; j < 4; j++) {
                sum_products(prec, *S[j], {{1.0, &VJ, a[j].get()}, {-1.0, &ct, b[j].get()}}, false);
                sum_products(prec, *VaS[j], {{1.0, &V, a[j].get()}}, false);
            }
        }

        std::array<Spinor, 3> da;
        gradient4(a, D, da, mra);
        Spinor ha = make_spinor(mra);
        apply_h0_plus(prec, ha, a, da, M, c, 0.0);
        double na = sq_norm(a);
        double e_h0 = dotS(a, ha).real(), e_S = dotS(a, S).real(), e_V = dotS(a, VaS).real();
        double e_new = (e_h0 + e_S) / na - M;
        double jk = (e_S - e_V) / na;
        etot = 2.0 * e_new - jk;
        eps_old = eps;
        eps = e_new;

        double mu = std::sqrt(-eps * (2.0 * M + eps)) / c;
        HelmholtzOperator H(mra, mu, prec);
        Spinor g = make_spinor(mra);
        { Stage st("helmholtz"); for (int j = 0; j < 4; j++) if (live(*S[j])) { apply(prec, *g[j], H, *S[j]); g[j]->rescale(1.0 / (4.0 * M_PI)); } }
        std::array<Spinor, 3> dg;
        gradient4(g, D, dg, mra);
        Spinor np = make_spinor(mra);
        apply_h0_plus(prec, np, g, dg, M, c, M + eps);
        { double f = -1.0 / (c * c); for (auto &t : np) if (live(*t)) t->rescale(f); }
        { double n2 = sq_norm(np); for (auto &t : np) if (live(*t)) t->rescale(1.0 / std::sqrt(n2)); }
        if (mix < 1.0 and it > 0) {
            Spinor mx = make_spinor(mra);
            for (int j = 0; j < 4; j++) lincomb(prec, *mx[j], {{mix, np[j].get()}, {1.0 - mix, a[j].get()}});
            np = std::move(mx);
            double n2 = sq_norm(np); for (auto &t : np) if (live(*t)) t->rescale(1.0 / std::sqrt(n2));
        }
        { Stage st("crop"); for (auto &t : np) if (live(*t)) t->crop(prec, 1.0, false); }
        a = std::move(np);
        iters = it + 1;
        std::printf("it %2d  eps = %.8f  <J-K> = %.8f  Etot = %.8f  d_eps = %.2e  nodes = %d\n", it, eps, jk, etot, eps - eps_old, nodes(a));
        { static int ok_cnt = 0; ok_cnt = (std::abs(eps - eps_old) < 0.01 * prec * std::abs(eps)) ? ok_cnt + 1 : 0; if (ok_cnt >= 2 and it > 2) { conv = true; break; } } // two consecutive small steps
    }
    {
        Spinor b = kramers(prec, a, mra);
        std::printf("CHECK  <b|a> = %.2e + i %.2e\n", dotS(b, a).real(), dotS(b, a).imag());
    }
    std::printf("RESULT 4c-He Z=%g prec=%g k=%d  eps=%.8f  Etot(shifted)=%.8f  nodes=%d  sizeKB=%ld\n", Z, prec, k, eps, etot, nodes(a), sizeKB(a));
    for (auto &kv : stats) std::printf("STAGE %-10s %8.3f s\n", kv.first.c_str(), kv.second.seconds);
    bench::write_row_4t("helike", "b0_helike", Z, prec, k, iters, eps, etot, nodes(a), (long)sizeKB(a), conv ? "ok" : "fail", conv ? "" : "maxit");
    return 0;
}
