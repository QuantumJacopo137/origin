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

#include <sys/resource.h>

// ---------------------------------------------------------------------------------------------------------------------------------
// Be-like closed shell 1s^2 2s^2, 4c layout: orbitals a_1, a_2 (4 complex trees each) and their Kramers partners b_i = K a_i (made on the fly).
//   S_1 = (V + C1 + 2 C2) a_1 - a_2 C[a_2^+ a_1] - b_2 C[b_2^+ a_1]
//   S_2 = (V + 2 C1 + C2) a_2 - a_1 conj(C[a_2^+ a_1]) + b_1 C[b_2^+ a_1]
// (C_j = C[rho_j]; b_j^+ a_j = 0 by time reversal and is skipped; b_1^+ a_2 = -b_2^+ a_1 and a_1^+ a_2 = conj(a_2^+ a_1) save two Poisson solves.)
// Update as in b_qq_belike: Fock 2x2 (real parts), rotate, Helmholtz with each eigenvalue, Gram-Schmidt. Usage: b0_lih Z prec k maxit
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
// out_j = sum_t c_t * s_t * in_t_j  (scalar tree times spinor), skipping dead trees
static void spin_lincomb(double prec, Spinor &out, const std::vector<std::pair<double, Spinor *>> &terms) {
    for (int j = 0; j < 4; j++) {
        std::vector<std::pair<ComplexDouble, Tree *>> t;
        for (auto &p : terms) t.push_back({cd(p.first), (*p.second)[j].get()});
        lincomb(prec, *out[j], t);
    }
}
static void crop4(Spinor &s, double prec) { for (auto &t : s) if (live(*t)) t->crop(prec, 1.0, false); }
static void normalize4(Spinor &s) { double n2 = sq_norm(s); scale(s, 1.0 / std::sqrt(n2)); }


// LiH: Li (Z=3) at the origin, H (Z=1) at z = 3.015 bohr; finite Gaussian nuclei. Total E = shifted electronic E + 3/3.015.
static inline double rLi(const mrcpp::Coord<3> &r) { return std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]); }
static inline double rH(const mrcpp::Coord<3> &r) { return std::sqrt(r[0] * r[0] + r[1] * r[1] + (r[2] - 3.015) * (r[2] - 3.015)); }
static inline double nucg(double Z, double r) { const double rms = 2.444 * 1.8897261246e-5; /* Li-7 rms charge radius, assumed; H and others from the table */ const double zeta = (Z > 2.5 && Z < 3.5) ? 1.5 / (rms * rms) : bench::nuclear_zeta(Z); const double sz = std::sqrt(zeta); return (r < 1e-12) ? -Z * 2.0 * sz / std::sqrt(M_PI) : -Z * std::erf(sz * r) / r; }
static inline double lih_pot(const mrcpp::Coord<3> &r) { return nucg(3.0, rLi(r)) + nucg(1.0, rH(r)); }

int main(int argc, char **argv) {
    bench::init_logging();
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

    auto V_fn = [Z, prec](const Coord<3> &r) -> ComplexDouble {
        double rr = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        return lih_pot(r);
    };
    Tree V(mra);
    project<3, ComplexDouble>(prec, V, V_fn);

    // Slater-type start, upper-up component only (the iteration generates the others)
    std::vector<Spinor> o;
    o.push_back(make_spinor(mra));
    o.push_back(make_spinor(mra));
    {
        const double z1 = Z - 0.3, a2 = (Z - 2.05) / 2.0;
        project<3, ComplexDouble>(prec, *o[0][0], [z1](const Coord<3> &r) -> ComplexDouble { return std::exp(-2.7 * rLi(r)); });
        project<3, ComplexDouble>(prec, *o[1][0], [a2](const Coord<3> &r) -> ComplexDouble { double rr = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]); return (std::exp(-0.7 * rLi(r)) + 0.5 * std::exp(-1.0 * rH(r))); });
    }
    normalize4(o[0]);
    {
        const double s = dotS(o[0], o[1]).real();
        Spinor t = make_spinor(mra);
        spin_lincomb(prec, t, {{1.0, &o[1]}, {-s, &o[0]}});
        o[1] = std::move(t);
        normalize4(o[1]);
    }
    std::fprintf(stderr, "start: nodes 1s %d  2s %d  overlap %.2e\n", nodes(o[0]), nodes(o[1]), dotS(o[0], o[1]).real());

    double eps[2] = {-4.5, -0.3}, eps_old[2] = {1e9, 1e9}, etot = 0.0, etot_old = 0.0;
    int iters = 0, nn = 0;
    long sz = 0;
    bool conv = false;
    const double cpu_total0 = cpu_now();
    for (int it = 0; it < maxit; it++) {
        auto t_it = std::chrono::steady_clock::now();
        const double cpu0 = cpu_now();
        Spinor b1 = kramers(prec, o[0], mra), b2 = kramers(prec, o[1], mra);

        // Coulomb potentials of both pairs
        Tree C1(mra), C2(mra);
        for (int j = 0; j < 2; j++) {
            Stage st("poisson");
            Tree rho(mra);
            { std::vector<std::tuple<double, Tree *, Tree *>> t; for (int q = 0; q < 4; q++) t.push_back({1.0, o[j][q].get(), o[j][q].get()}); sum_products(prec, rho, t, true); }
            apply(prec, j == 0 ? C1 : C2, Pois, rho);
        }
        // two off-diagonal transition potentials
        Tree Cta(mra), Ctb(mra), Ctac(mra);
        {
            Stage st("poisson");
            Tree ta(mra), tb(mra);
            { std::vector<std::tuple<double, Tree *, Tree *>> t; for (int q = 0; q < 4; q++) t.push_back({1.0, o[1][q].get(), o[0][q].get()}); sum_products(prec, ta, t, true); }
            { std::vector<std::tuple<double, Tree *, Tree *>> t; for (int q = 0; q < 4; q++) t.push_back({1.0, b2[q].get(), o[0][q].get()}); sum_products(prec, tb, t, true); }
            if (live(ta)) apply(prec, Cta, Pois, ta);
            if (live(tb)) apply(prec, Ctb, Pois, tb);
            conj_copy(prec, Ctac, 1.0, Cta);
        }
        Tree W1(mra), W2(mra);
        { Stage st("fockpot"); lincomb(prec, W1, {{cd(1.0), &C1}, {cd(2.0), &C2}}); lincomb(prec, W2, {{cd(2.0), &C1}, {cd(1.0), &C2}}); }

        // Wk_i = (2J - K) a_i ; S_i = V a_i + Wk_i ; T_i = h0 a_i + S_i
        std::vector<Spinor> S, T;
        double Wexp = 0.0;
        for (int i = 0; i < 2; i++) {
            S.push_back(make_spinor(mra));
            T.push_back(make_spinor(mra));
            Spinor Wk = make_spinor(mra), Va = make_spinor(mra);
            {
                Stage st("exchange");
                for (int q = 0; q < 4; q++) {
                    if (i == 0) sum_products(prec, *Wk[q], {{1.0, i == 0 ? &W1 : &W2, o[i][q].get()}, {-1.0, &Cta, o[1][q].get()}, {-1.0, &Ctb, b2[q].get()}}, false);
                    else sum_products(prec, *Wk[q], {{1.0, &W2, o[i][q].get()}, {-1.0, &Ctac, o[0][q].get()}, {+1.0, &Ctb, b1[q].get()}}, false);
                }
            }
            {
                Stage st("product");
                for (int q = 0; q < 4; q++) sum_products(prec, *Va[q], {{1.0, &V, o[i][q].get()}}, false);
            }
            Wexp += dotS(o[i], Wk).real();
            spin_lincomb(prec, S[i], {{1.0, &Va}, {1.0, &Wk}});
            {
                std::array<Spinor, 3> da;
                gradient4(o[i], D, da, mra);
                Spinor ha = make_spinor(mra);
                apply_h0_plus(prec, ha, o[i], da, M, c, 0.0);
                spin_lincomb(prec, T[i], {{1.0, &ha}, {1.0, &S[i]}});
            }
        }
        C1.clear(); C2.clear(); Cta.clear(); Ctb.clear(); Ctac.clear(); W1.clear(); W2.clear();

        // Fock matrix (real parts), diagonalise by rotating
        double F[2][2];
        for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) F[a][b] = dotS(o[a], T[b]).real();
        const double F01 = 0.5 * (F[0][1] + F[1][0]);
        const double asym = std::abs(F[0][1] - F[1][0]);
        const double mid = 0.5 * (F[0][0] + F[1][1]), rad = std::sqrt(0.25 * (F[0][0] - F[1][1]) * (F[0][0] - F[1][1]) + F01 * F01);
        const double lam[2] = {mid - rad, mid + rad};
        double v1x = 1.0, v1y = 0.0;
        if (std::abs(F01) > 1e-14) { v1x = F01; v1y = lam[0] - F[0][0]; double n = std::hypot(v1x, v1y); v1x /= n; v1y /= n; if (v1x < 0) { v1x = -v1x; v1y = -v1y; } }
        else if (F[0][0] > F[1][1]) { v1x = 0.0; v1y = 1.0; }
        const double v2x = -v1y, v2y = v1x;
        const double theta = std::atan2(v1y, v1x);
        Spinor r0 = make_spinor(mra), r1 = make_spinor(mra), s0 = make_spinor(mra), s1 = make_spinor(mra);
        {
            Stage st("rotate");
            spin_lincomb(prec, r0, {{v1x, &o[0]}, {v1y, &o[1]}});
            spin_lincomb(prec, r1, {{v2x, &o[0]}, {v2y, &o[1]}});
            spin_lincomb(prec, s0, {{v1x, &S[0]}, {v1y, &S[1]}});
            spin_lincomb(prec, s1, {{v2x, &S[0]}, {v2y, &S[1]}});
        }
        S.clear(); T.clear();
        eps_old[0] = eps[0]; eps_old[1] = eps[1];
        eps[0] = lam[0] - M; eps[1] = lam[1] - M;
        etot_old = etot;
        etot = 2.0 * (eps[0] + eps[1]) - Wexp;
        (void)r0; (void)r1;

        // Helmholtz update
        Spinor *src[2] = {&s0, &s1};
        std::vector<Spinor> nw;
        for (int i = 0; i < 2; i++) {
            const double ee = std::min(eps[i], -0.1); /* safeguard: a positive trial eigenvalue early on must not give a negative mu^2 */
            const double mu = std::sqrt(-ee * (2.0 * M + ee)) / c;
            HelmholtzOperator H(mra, mu, prec);
            Spinor g = make_spinor(mra);
            { Stage st("helmholtz"); for (int q = 0; q < 4; q++) if (live(*(*src[i])[q])) { apply(prec, *g[q], H, *(*src[i])[q]); g[q]->rescale(1.0 / (4.0 * M_PI)); } }
            std::array<Spinor, 3> dg;
            gradient4(g, D, dg, mra);
            Spinor np = make_spinor(mra);
            apply_h0_plus(prec, np, g, dg, M, c, M + ee);
            scale(np, -1.0 / (c * c));
            normalize4(np);
            { Stage st("crop"); crop4(np, prec); }
            nw.push_back(std::move(np));
        }
        {
            Stage st("orthonormalise");
            const double s = dotS(nw[0], nw[1]).real();
            Spinor t = make_spinor(mra);
            spin_lincomb(prec, t, {{1.0, &nw[1]}, {-s, &nw[0]}});
            nw[1] = std::move(t);
            normalize4(nw[1]);
        }
        o[0] = std::move(nw[0]);
        o[1] = std::move(nw[1]);
        nn = nodes(o[0]) + nodes(o[1]);
        sz = sizeKB(o[0]) + sizeKB(o[1]);
        iters = it + 1;
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_it).count(), cpu = cpu_now() - cpu0;
        std::printf("it %2d  eps1s = %.6f  eps2s = %.6f  E = %.6f  dE = %.2e  rot = %.1e (asym %.1e)  nodes = %d (1s %d, 2s %d)\n", it, eps[0], eps[1], etot, etot - etot_old, theta, asym, nn, nodes(o[0]), nodes(o[1]));
        std::printf("ITER %d  wall %.1f s  cpu %.1f s  stored %.0f MB  peakRSS %.0f MB\n", it, wall, cpu, sz / 1024.0, peak_mb());
        std::fflush(stdout);
        {
            static int ok_cnt = 0;
            const bool small = std::abs(eps[0] - eps_old[0]) < 0.01 * prec * std::abs(eps[0]) and std::abs(eps[1] - eps_old[1]) < 0.01 * prec * std::abs(eps[1]) and std::abs(etot - etot_old) < 0.01 * prec * std::abs(etot);
            ok_cnt = small ? ok_cnt + 1 : 0;
            if (ok_cnt >= 2 and it > 2) { conv = true; break; }
        }
    }
    std::printf("RESULT 4c-LiH Z=%g prec=%g k=%d  eps1s=%.8f eps2s=%.8f Etot(shifted)=%.8f  nodes=%d  sizeKB=%ld  cpu=%.1f s  peakRSS=%.0f MB  %s\n", Z, prec, k, eps[0], eps[1], etot, nn, sz, cpu_now() - cpu_total0, peak_mb(), conv ? "converged" : "NOT converged");
    for (auto &kv : stats) std::printf("STAGE %-14s %8.3f s\n", kv.first.c_str(), kv.second.seconds);
    bench::write_row_4t("lih", "b0_lih", Z, prec, k, iters, eps[0], etot, nn, sz, conv ? "ok" : "fail", conv ? "" : "maxit");
    return 0;
}
