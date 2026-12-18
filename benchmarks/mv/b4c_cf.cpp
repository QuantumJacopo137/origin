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

// CF-4c: the headline 4c baseline. Dirac-Coulomb Hartree-Fock with every spinor a CompFunction<3> of four complex trees (L-up, L-down, S-up, S-down),
// both Kramers partners stored. Public CompFunction API wherever it works: linear_combination (also with conjugation), dot, rescale, crop,
// make_density, multiply (spinor x spinor with conjugation), apply of Poisson/Helmholtz, and the derivative apply with a 4x4 metric for alpha_k.
// Built in this driver from public calls (the API has no such operation, CompFunction is not changed):
//   - scalar field x spinor products (multiply() of two CompFunctions needs the same number of components): tree-level multiply per component;
//   - the Kramers partner (-conj(phi1), conj(phi0), -conj(phi3), conj(phi2)): conjugating linear_combination, then the component trees are re-ordered;
//   - the diagonal part (shift + M beta) psi: per-component rescale of a copy; the symmetric Loewdin step: dot() overlaps and a linear_combination;
//   - the Helmholtz apply skips components that are identically zero (iteration 0 starts with a large-up component only).
// Same nuclear model, start guess, Loewdin step and convergence test as b_qq_gen.cpp and b_mv2_belike.cpp. At most two Kramers pairs.
// Usage: b4c_cf Z prec k maxit      env: SYSTEM  RESULT_CSV  REPEAT  CLIGHT
#include "BenchCommon.h"
#include "E123Trace.h"
#include "StartGuess.h"

#include "trees/FunctionTreeVector.h"

#include "core/InterpolatingBasis.h"
#include "operators/ABGVOperator.h"
#include "operators/HelmholtzOperator.h"
#include "operators/PoissonOperator.h"
#include "treebuilders/add.h"
#include "treebuilders/apply.h"
#include "treebuilders/multiply.h"
#include "treebuilders/project.h"
#include "trees/BoundingBox.h"
#include "trees/FunctionTree.h"
#include "trees/MultiResolutionAnalysis.h"
#include "utils/CompFunction.h"
#include "utils/Printer.h"

#include <Eigen/Dense>

#include <array>
#include <chrono>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace mrcpp;
using CF = CompFunction<3>;
// CompFunction's move constructor is declared in the library header but never defined (library code is out of scope here).
// Its copy constructor is shallow (shares func_ptr), so a move is exactly a copy: define it here, benchmark-only.
namespace mrcpp {
template <> CompFunction<3>::CompFunction(CompFunction<3> &&c) : CompFunction(static_cast<const CompFunction<3> &>(c)) {}
} // namespace mrcpp
using CTree = FunctionTree<3, ComplexDouble>;
using RTree = FunctionTree<3, double>;

static const ComplexDouble I_C(0.0, 1.0);
static std::map<std::string, double> stage_time;
struct Stage {
    std::string name;
    std::chrono::steady_clock::time_point t0;
    explicit Stage(const std::string &n)
            : name(n)
            , t0(std::chrono::steady_clock::now()) {}
    ~Stage() { stage_time[name] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
};

static ComplexDouble cd(double x) { return ComplexDouble(x, 0.0); }
static bool live(const CTree &t) { return t.getSquareNorm() > 0.0; }

/// A spinor: four complex zero trees
static CF make_spinor() {
    CF f;
    f.defcomplex();
    f.alloc(4);
    return f;
}
/// One-component complex or real function (a scalar field)
static CF make_scalar(bool complex) {
    CF f;
    if (complex) f.defcomplex(); else f.defreal();
    f.alloc(1);
    return f;
}
static double norm2(CF &f) { return f.getSquareNorm(); }
static void normalize(CF &f) { f.rescale(1.0 / std::sqrt(norm2(f))); }
static void lincomb(double prec, CF &out, const std::vector<ComplexDouble> &c, std::vector<CF> &in, bool conjugate = false) { linear_combination(out, c, in, prec, conjugate); }

/// Kramers partner (-conj(phi1), conj(phi0), -conj(phi3), conj(phi2)): conjugate, then re-order the component trees
static CF kramers(double prec, CF &a) {
    CF cj;
    std::vector<CF> in = {a};
    lincomb(prec, cj, {cd(1.0)}, in, true);
    std::swap(cj.CompC[0], cj.CompC[1]);
    std::swap(cj.CompC[2], cj.CompC[3]);
    cj.CompC[0]->rescale(cd(-1.0));
    cj.CompC[2]->rescale(cd(-1.0));
    return cj;
}

/// Metric of alpha_k for the derivative apply: out component o = metric[i][o] * d_k (in component i); alpha_k = [[0, sigma_k], [sigma_k, 0]]
static void alpha_metric(int k, ComplexDouble m[4][4]) {
    const ComplexDouble sg[3][2][2] = {{{0.0, 1.0}, {1.0, 0.0}}, {{0.0, -I_C}, {I_C, 0.0}}, {{1.0, 0.0}, {0.0, -1.0}}};
    for (int i = 0; i < 4; i++)
        for (int o = 0; o < 4; o++) m[i][o] = 0.0;
    for (int o = 0; o < 4; o++)
        for (int i = 0; i < 4; i++)
            if ((o < 2) != (i < 2)) m[i][o] = sg[k][o % 2][i % 2];
}
static ComplexDouble g_metric[3][4][4];

/// out = (h0 + shift) psi with h0 = M beta + c alpha.p, p = -i grad: (shift + M s_j) psi_j - i c sum_k (alpha_k d_k psi)_j, s = (+1, +1, -1, -1)
static CF h0_plus(double prec, CF &psi, ABGVOperator<3> &D, double M, double c, double shift) {
    std::vector<CF> parts(4);
    {
        Stage st("derivative");
        for (int k = 0; k < 3; k++) apply(parts[1 + k], D, psi, k, g_metric[k]);
    }
    Stage st("h0");
    std::vector<CF> one = {psi};
    lincomb(-1.0, parts[0], {cd(1.0)}, one); // exact copy (prec < 0: same grid, no refinement)
    for (int j = 0; j < 4; j++) parts[0].CompC[j]->rescale(cd(shift + (j < 2 ? M : -M)));
    CF out;
    lincomb(prec, out, {cd(1.0), -I_C * c, -I_C * c, -I_C * c}, parts);
    return out;
}

/// out_j = sum_t coef_t * pot_t * spin_t,j (a scalar tree times a spinor component, tree level)
struct PotTerm {
    double coef;
    CTree *pot;
    CF *spin;
};
static CF prod_sum(double prec, const std::vector<PotTerm> &terms) {
    Stage st("exchange");
    CF out = make_spinor();
    for (int j = 0; j < 4; j++) {
        std::vector<std::unique_ptr<CTree>> tmp;
        FunctionTreeVector<3, ComplexDouble> v;
        for (const PotTerm &t : terms) {
            CTree *B = t.spin->CompC[j];
            if (not live(*t.pot) or not live(*B)) continue;
            tmp.push_back(std::make_unique<CTree>(t.pot->getMRA()));
            multiply(prec, *tmp.back(), cd(t.coef), *t.pot, *B, -1, false, false, false);
            if (live(*tmp.back())) v.push_back({cd(1.0), tmp.back().get()});
        }
        if (not v.empty()) add(prec, *out.CompC[j], v);
    }
    return out;
}

/// Sum of the component trees of a CompFunction whose components are densities (real) or complex products
template <class T> static void sum_components(double prec, FunctionTree<3, T> &out, FunctionTree<3, T> **comps, int n) {
    FunctionTreeVector<3, T> v;
    for (int j = 0; j < n; j++)
        if (comps[j] != nullptr and comps[j]->getSquareNorm() > 0.0) v.push_back({T(1.0), comps[j]});
    if (not v.empty()) add(prec, out, v);
}

/// rho = sum_c conj(a_c) a_c as a real scalar CompFunction
static CF density(double prec, CF &a) {
    Stage st("poisson");
    CF dens = make_spinor(); // preallocated: make_density needs an allocated output
    CF rho = make_scalar(false);
    {
        e123::Tm tm("t_form_s");
        make_density(dens, a, prec);
        sum_components<double>(prec, *rho.CompD[0], dens.CompD, 4);
    }
    return rho;
}
/// t = sum_c conj(x_c) y_c as a complex scalar CompFunction
static CF transition(double prec, CF &x, CF &y, int id = 0) {
    Stage st("poisson");
    CF prod = make_spinor();
    CF t = make_scalar(true);
    {
        e123::Tm tm("t_form_s");
        multiply(prec, prod, 1.0, x, y, -1, false, false, true);
        sum_components<ComplexDouble>(prec, *t.CompC[0], prod.CompC, 4);
    }
    if (e123::on()) {
        for (int j = 0; j < 4; j++) e123::note("pd_comp_nodes", id * 10 + j, prod.CompC[j]->getNNodes());
        e123::note("pd_nodes", id, t.CompC[0]->getNNodes());
    }
    return t;
}
static CF poisson(double prec, PoissonOperator &P, CF &in) {
    CF out;
    {
        e123::Tm tm("t_solve_s");
        apply(prec, out, P, in);
    }
    return out;
}

/// E2 control (env E2_WHOLE_NORM, default 0 = off). Only the Helmholtz apply and the final crop are changed (see E123_README.md).
///   1: refine and crop all four components against the norm of the whole orbital, as the single-tree representations do, instead of each
///      component's own norm. This costs accuracy (the small component is amplified by c in the large-component equation): a smoke test of
///      H-like Z=1 at 1e-3 gave an energy of -0.62 instead of -0.51. Kept to document that.
///   2: noise-floor variant: only a component whose norm is below 0.1 prec times the norm of the whole orbital (a numerically vanishing
///      component, e.g. the L-down tree of an s state) is refined/cropped against the whole norm, i.e. it is no longer resolved against
///      its own (noise-level) norm; every other component keeps its own norm, as in the reference.
static int whole_norm_mode() {
    static const int w = std::getenv("E2_WHOLE_NORM") != nullptr ? std::atoi(std::getenv("E2_WHOLE_NORM")) : 0;
    return w;
}
static bool whole_norm() { return whole_norm_mode() > 0; }
/// Is component j of f below the noise floor 0.1 prec ||f|| (always true for mode 1: every component uses the whole norm)?
static bool use_whole(double prec, CF &f, int j) {
    if (whole_norm_mode() == 1) return true;
    double tot = 0.0;
    for (int i = 0; i < 4; i++) tot += f.CompC[i]->getSquareNorm();
    return f.CompC[j]->getSquareNorm() < 0.01 * prec * prec * tot;
}

/// Helmholtz on all components: the public apply when every component is non-zero, otherwise a component loop that skips the zero ones
static CF helmholtz(double prec, HelmholtzOperator &H, CF &in) {
    Stage st("helmholtz");
    bool all = true;
    for (int j = 0; j < 4; j++) all = all and live(*in.CompC[j]);
    CF out;
    if (whole_norm()) {   // E2: the dominant component sets the scale (relative to its own norm, = the whole orbital to ~1e-5); the others get the same absolute threshold
        out = make_spinor();
        int big = 0;
        for (int j = 1; j < 4; j++)
            if (in.CompC[j]->getSquareNorm() > in.CompC[big]->getSquareNorm()) big = j;
        apply(prec, *out.CompC[big], H, *in.CompC[big]);
        const double ref = std::sqrt(out.CompC[big]->getSquareNorm());
        for (int j = 0; j < 4; j++) {
            if (j == big or not live(*in.CompC[j])) continue;
            if (use_whole(prec, in, j)) apply(prec * ref, *out.CompC[j], H, *in.CompC[j], -1, true);
            else apply(prec, *out.CompC[j], H, *in.CompC[j]);
        }
        return out;
    }
    if (all) {
        apply(prec, out, H, in);
        return out;
    }
    out = make_spinor();
    for (int j = 0; j < 4; j++)
        if (live(*in.CompC[j])) apply(prec, *out.CompC[j], H, *in.CompC[j]);
    return out;
}

/// Symmetric Loewdin step on the representatives and their partners (restricted conditions as in the 1B/1H step): new reps = columns of G^{-1/2}
static std::vector<CF> lowdin(double prec, std::vector<CF> &rep, double *smallest) {
    const int N = static_cast<int>(rep.size());
    std::vector<CF> all; // interleaved (a_0, b_0, a_1, b_1, ...)
    for (int i = 0; i < N; i++) {
        all.push_back(rep[i]);
        all.push_back(kramers(prec, rep[i]));
    }
    Eigen::MatrixXcd G(2 * N, 2 * N);
    for (int p = 0; p < 2 * N; p++)
        for (int q = 0; q < 2 * N; q++) G(p, q) = dot(all[p], all[q]);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(0.5 * (G + G.adjoint()));
    if (smallest != nullptr) *smallest = es.eigenvalues().minCoeff();
    if (es.eigenvalues().minCoeff() < 1.0e-10) MSG_ABORT("Gram matrix of the representatives is singular");
    const Eigen::MatrixXcd R = es.eigenvectors() * es.eigenvalues().cwiseSqrt().cwiseInverse().asDiagonal() * es.eigenvectors().adjoint();
    std::vector<CF> out(N);
    for (int j = 0; j < N; j++) {
        std::vector<ComplexDouble> c(2 * N);
        for (int p = 0; p < 2 * N; p++) c[p] = R(p, 2 * j);
        lincomb(prec, out[j], c, all);
        normalize(out[j]);
    }
    return out;
}

int main(int argc, char **argv) {
    bench::init_logging();
    const double Z = (argc > 1) ? std::atof(argv[1]) : 4.0;
    const double prec = (argc > 2) ? std::atof(argv[2]) : 1.0e-3;
    const int k = (argc > 3) ? std::atoi(argv[3]) : 7;
    const int maxit = (argc > 4) ? std::atoi(argv[4]) : 60;
    const bench::System sys = bench::system_from_env(Z);
    const int N = sys.N;
    const bool hl = not sys.ee; // one electron: no electron-electron terms
    if (N > 2) MSG_ABORT("b4c_cf handles at most two Kramers pairs");
    const double c = bench::light_speed(), M = c * c;
    Printer::init(0);

    BoundingBox<3> box(-4, {-1, -1, -1}, {2, 2, 2}); // [-16,16]^3
    InterpolatingBasis basis(k);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    SetdefaultMRA(&mra);
    ABGVOperator<3> D(mra, 0.0, 0.0);
    PoissonOperator Pois(mra, prec);
    for (int kk = 0; kk < 3; kk++) alpha_metric(kk, g_metric[kk]);

    RTree V(mra);
    {
        Stage st("project");
        std::function<double(const Coord<3> &)> f = [&sys](const Coord<3> &r) { return bench::nuclear_attraction(sys, r); };
        project<3>(prec, V, f);
    }

    // ---- start: the common analytic guess (large-up component only), then the Loewdin step ----
    std::vector<CF> a;
    {
        Stage st("project");
        const Coord<3> probe{0.37, -0.21, 0.58};
        for (int i = 0; i < N; i++) {
            a.push_back(make_spinor());
            for (int j = 0; j < 4; j++) {
                if (std::abs(bench::start_guess(sys, i, probe)[j]) == 0.0) continue; // zero component stays a zero tree
                std::function<ComplexDouble(const Coord<3> &)> f = [&sys, i, j](const Coord<3> &r) { return bench::start_guess(sys, i, r)[j]; };
                project<3, ComplexDouble>(prec, *a[i].CompC[j], f);
            }
        }
        double sm = 0.0;
        a = lowdin(prec, a, &sm);
        std::fprintf(stderr, "start: %d pairs, smallest overlap eigenvalue %.3e\n", N, sm);
    }

    std::vector<double> eps(N);
    for (int i = 0; i < N; i++) eps[i] = bench::start_energy(sys, i);
    bench::Convergence conv_test(prec);
    double etot = 0.0, etot_old = 0.0, update = 0.0;
    int iters = 0;
    long nn = 0, sz = 0;
    bool conv = false;
    bench::mark_setup_done();
    for (int it = 0; it < maxit; it++) {
        std::vector<CF> b;
        for (int i = 0; i < N; i++) b.push_back(kramers(prec, a[i]));

        // ---- Coulomb: direct potentials C[n_i], the transition potentials C[a_1^+ a_0] and C[b_1^+ a_0] (N = 2) ----
        std::vector<CF> rho(N), C(N);
        CF Cta, Ctb, Ctac;
        if (not hl) {
            for (int i = 0; i < N; i++) {
                rho[i] = density(prec, a[i]);
                Stage st("poisson");
                C[i] = poisson(prec, Pois, rho[i]);
                if (e123::on()) {
                    e123::note("dens_nodes", i, rho[i].CompD[0]->getNNodes());
                    e123::note("pot_nodes", i, C[i].CompD[0]->getNNodes());
                }
            }
            if (N == 2) {
                CF ta = transition(prec, a[1], a[0], 0), tb = transition(prec, b[1], a[0], 1);
                Stage st("poisson");
                Cta = poisson(prec, Pois, ta);
                Ctb = poisson(prec, Pois, tb);
                if (e123::on()) {
                    e123::note("pot_nodes", 10, Cta.CompC[0]->getNNodes());
                    e123::note("pot_nodes", 11, Ctb.CompC[0]->getNNodes());
                }
                std::vector<CF> in = {Cta};
                lincomb(prec, Ctac, {cd(1.0)}, in, true); // C[a_0^+ a_1] = conj(C[a_1^+ a_0])
            }
        }

        // ---- sources S_i = (V + 2 sum_b C_b - C_i) a_i - exchange; Wexp_i = <a_i| (2J - K) a_i> ----
        std::vector<CF> S(N);
        std::vector<double> Wexp(N, 0.0);
        for (int i = 0; i < N; i++) {
            RTree Veff(mra);
            {
                FunctionTreeVector<3, double> terms;
                terms.push_back({1.0, &V});
                if (not hl) {
                    terms.push_back({-1.0, C[i].CompD[0]});
                    for (int j = 0; j < N; j++) terms.push_back({2.0, C[j].CompD[0]});
                }
                add(prec, Veff, terms);
            }
            std::unique_ptr<CTree> Vc(Veff.CopyTreeToComplex());
            std::vector<PotTerm> terms = {{1.0, Vc.get(), &a[i]}};
            if (N == 2 and not hl) {
                if (i == 0) {
                    terms.push_back({-1.0, Cta.CompC[0], &a[1]});
                    terms.push_back({-1.0, Ctb.CompC[0], &b[1]});
                } else {
                    terms.push_back({-1.0, Ctac.CompC[0], &a[0]});
                    terms.push_back({+1.0, Ctb.CompC[0], &b[0]});
                }
            }
            S[i] = prod_sum(prec, terms);
            if (not hl) Wexp[i] = dot(a[i], S[i]).real() - dot(V, *rho[i].CompD[0]);
        }
        C.clear();
        rho.clear();
        Cta = CF();
        Ctb = CF();
        Ctac = CF();

        // ---- Fock matrix F_ab = Re <a_a| (h0 + S_b) a_b>, diagonalised by a plane rotation ----
        double F[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
        for (int bb = 0; bb < N; bb++) {
            CF h0a = h0_plus(prec, a[bb], D, M, c, 0.0);
            for (int aa = 0; aa < N; aa++) F[aa][bb] = dot(a[aa], h0a).real() + dot(a[aa], S[bb]).real();
        }
        double lam[2] = {F[0][0], F[1][1]}, v1x = 1.0, v1y = 0.0;
        if (N == 2) {
            const double asym = std::abs(F[0][1] - F[1][0]);
            if (asym > 1.0e-6 * std::max(1.0, std::abs(F[0][0]))) std::fprintf(stderr, "warning: Fock matrix asymmetry %.2e\n", asym);
            const double F01 = 0.5 * (F[0][1] + F[1][0]);
            const double mid = 0.5 * (F[0][0] + F[1][1]), rad = std::sqrt(0.25 * (F[0][0] - F[1][1]) * (F[0][0] - F[1][1]) + F01 * F01);
            lam[0] = mid - rad;
            lam[1] = mid + rad;
            if (std::abs(F01) > 1e-14) {
                v1x = F01;
                v1y = lam[0] - F[0][0];
                const double nn1 = std::hypot(v1x, v1y);
                v1x /= nn1;
                v1y /= nn1;
                if (v1x < 0) { v1x = -v1x; v1y = -v1y; }
            } else if (F[0][0] > F[1][1]) {
                v1x = 0.0;
                v1y = 1.0;
            }
        }
        const double v2x = -v1y, v2y = v1x;
        std::vector<CF> s(N);
        {
            Stage st("rotate");
            if (N == 2) {
                std::vector<CF> in = {S[0], S[1]};
                lincomb(prec, s[0], {cd(v1x), cd(v1y)}, in);
                lincomb(prec, s[1], {cd(v2x), cd(v2y)}, in);
            } else {
                s = S;
            }
        }
        S.clear();
        double sum_eps = 0.0, sum_W = 0.0;
        for (int j = 0; j < N; j++) {
            eps[j] = lam[j] - M;
            sum_eps += eps[j];
            sum_W += Wexp[j];
        }
        etot_old = etot;
        etot = hl ? sum_eps : 2.0 * sum_eps - sum_W;

        // ---- Helmholtz update ----
        std::vector<CF> nw(N);
        for (int j = 0; j < N; j++) {
            const double ee = std::min(eps[j], -0.1); // safeguard: a positive trial eigenvalue early on must not give a negative mu^2
            const double mu = std::sqrt(-ee * (2.0 * M + ee)) / c;
            HelmholtzOperator H(mra, mu, prec);
            CF g = helmholtz(prec, H, s[j]);
            s[j] = CF();
            nw[j] = h0_plus(prec, g, D, M, c, M + ee);
            nw[j].rescale(-1.0 / (c * c) / (4.0 * M_PI)); // MRCPP kernel is exp(-mu r)/r
            normalize(nw[j]);
            Stage sc("crop");
            if (whole_norm()) {   // E2: absolute threshold from the norm of the whole orbital (= 1 after normalize) for the components that use it
                const double nrm = std::sqrt(norm2(nw[j]));
                for (int q = 0; q < 4; q++) {
                    if (use_whole(prec, nw[j], q)) nw[j].CompC[q]->crop(prec * nrm, 1.0, true);
                    else nw[j].CompC[q]->crop(prec, 1.0, false);
                }
            } else nw[j].crop(prec, false);
        }
        s.clear();
        double smallest = 0.0;
        {
            Stage st("orthonormalise");
            nw = lowdin(prec, nw, &smallest);
        }
        {   // update norm: residual of the new representatives against the old ones and their Kramers partners
            double worst = 0.0;
            for (int i = 0; i < N; i++) {
                double in = 0.0;
                for (int j = 0; j < N; j++) in += std::norm(dot(a[j], nw[i])) + std::norm(dot(b[j], nw[i]));
                worst = std::max(worst, std::sqrt(std::max(0.0, 1.0 - in)));
            }
            update = worst;
        }
        a = nw;
        b.clear();
        nn = 0;
        for (int i = 0; i < N; i++) nn += a[i].getNNodes(); // representatives only, as in the other types (partners are rebuilt each iteration)
        iters = it + 1;
        bench::iter_log(it, eps, etot, etot - etot_old, update, nn);
        if (e123::on()) {   // per-component node counts and squared norms of the representatives (E1)
            for (int i = 0; i < N; i++)
                for (int j = 0; j < 4; j++) {
                    e123::note("orb_nodes", i * 10 + j, a[i].CompC[j]->getNNodes());
                    e123::note("orb_norm2", i * 10 + j, a[i].CompC[j]->getSquareNorm());
                }
            e123::flush(it);
        }
        if (conv_test.update(it, eps, etot, not hl, update)) { conv = true; break; }
    }
    long sz_with_partners = 0;
    {   // stored size: representatives only (same rule as 2q, 1B, 1H); the 4c code also keeps the partners, their size goes into the note
        nn = 0;
        sz = 0;
        for (int i = 0; i < N; i++) {
            CF p = kramers(prec, a[i]);
            nn += a[i].getNNodes();
            sz += static_cast<long>(a[i].getSizeNodes());
            sz_with_partners += static_cast<long>(a[i].getSizeNodes()) + p.getSizeNodes();
        }
    }
    for (auto &kv : stage_time) std::printf("STAGE %-14s %8.3f s\n", kv.first.c_str(), kv.second);
    bench::RunRecord rec;
    rec.system = sys.name;
    rec.charge = sys.charge();
    rec.Z = sys.Z;
    rec.type = "CF-4c";
    rec.driver = "b4c_cf";
    rec.prec = prec;
    rec.k = k;
    rec.iters = iters;
    rec.npairs = N;
    rec.eps1 = eps[0];
    rec.eps2 = N > 1 ? eps[1] : 0.0;
    rec.etot = etot;
    rec.stored_kb = sz;
    rec.nodes = nn;
    rec.max_update_norm = conv_test.lastUpdate();
    rec.status = conv ? "ok" : "fail";
    rec.note = std::string(conv ? "" : "maxit;") + (whole_norm() ? "E2_WHOLE_NORM=" + std::to_string(whole_norm_mode()) + ";" : "") + "stored_kb_with_partners=" + std::to_string(sz_with_partners);
    bench::write_row_v3(rec);
    return 0;
}
