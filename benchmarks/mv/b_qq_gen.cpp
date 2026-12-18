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

// 2q: Dirac-Coulomb Hartree-Fock with each Kramers representative stored as a pair of quaternion trees (L, S), v3 recipe.
// One program for SYSTEM = hlike | helike | belike | lih | hgh | hgh1e (N <= 2 pairs). Uses the 2q optimisations of src/mv/QuatPairKernels.h
// (lazy permutations through perm_add, dot/pair density, fused Dirac operator); the old two-row kernels stay in b_qq_{hlike,helike,belike,lih}.cpp.
// Same nuclear model, start guess (embed_2q), Loewdin step and convergence test as b4c_cf.cpp and b_mv2_belike.cpp.
// Fock matrix and rotation use the scalar part of the quaternion overlaps (valid for atoms and for axial sigma states with the real start guess,
// as in the earlier 2q drivers).   Usage: b_qq_gen Z prec k maxit      env: SYSTEM  RESULT_CSV  REPEAT  CLIGHT  STAGE_LOG=1
#include "BenchCommon.h"
#include "E123Trace.h"
#include "StartGuess.h"

#include "core/InterpolatingBasis.h"
#include "functions/AnalyticFunction.h"
#include "mv/QuatPairKernels.h"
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
#include "utils/Printer.h"

#include <Eigen/Dense>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace mrcpp;
using Q = mv::Quaternion;
using QTree = mv::QuatTree;
using RTree = FunctionTree<3, double>;

static std::map<std::string, double> stage_time;
struct Stage {
    std::string name;
    std::chrono::steady_clock::time_point t0;
    explicit Stage(const std::string &n)
            : name(n)
            , t0(std::chrono::steady_clock::now()) {}
    ~Stage() { stage_time[name] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
};

struct Orb {
    QTree L, S;
    explicit Orb(const MultiResolutionAnalysis<3> &m)
            : L(m)
            , S(m) {}
    int nodes() { return L.getNNodes() + S.getNNodes(); }
    long kb() { return static_cast<long>(L.getSizeNodes()) + S.getSizeNodes(); }
};
/// Scalar part of <a|b> = <L_a|L_b> + <S_a|S_b>
static double ov(Orb &a, Orb &b) { return dot(a.L, b.L)[0] + dot(a.S, b.S)[0]; }
static double norm_orb(Orb &a) { return std::sqrt(a.L.getSquareNorm() + a.S.getSquareNorm()); }
static void normalize(Orb &a) {
    const double n = norm_orb(a);
    a.L.rescale(Q(1.0 / n));
    a.S.rescale(Q(1.0 / n));
}
static void crop2(Orb &a, double prec) {
    a.L.crop(prec, 1.0, false);
    a.S.crop(prec, 1.0, false);
}

/// out = sum_b c_b * in_b (both trees of the orbitals), one perm_add each
static void lincomb_orb(double prec, Orb &out, const std::vector<std::pair<double, Orb *>> &terms) {
    std::vector<mv::PermTerm<Q>> tl, ts;
    for (const auto &t : terms) {
        tl.push_back({t.first, mv::qq_id_perm, &t.second->L});
        ts.push_back({t.first, mv::qq_id_perm, &t.second->S});
    }
    mv::perm_add<Q>(prec, out.L, tl);
    mv::perm_add<Q>(prec, out.S, ts);
}

/// Symmetric Loewdin orthonormalisation of the representatives (real Gram matrix from the scalar overlaps)
static void lowdin(double prec, std::vector<std::unique_ptr<Orb>> &o, const MultiResolutionAnalysis<3> &mra, double *smallest) {
    const int N = static_cast<int>(o.size());
    Eigen::MatrixXd G(N, N);
    for (int a = 0; a < N; a++)
        for (int b = 0; b < N; b++) G(a, b) = ov(*o[a], *o[b]);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (G + G.transpose()));
    if (smallest != nullptr) *smallest = es.eigenvalues().minCoeff();
    if (es.eigenvalues().minCoeff() < 1.0e-10) MSG_ABORT("Gram matrix of the representatives is singular");
    const Eigen::MatrixXd R = es.eigenvectors() * es.eigenvalues().cwiseSqrt().cwiseInverse().asDiagonal() * es.eigenvectors().transpose();
    std::vector<std::unique_ptr<Orb>> nw;
    for (int j = 0; j < N; j++) {
        nw.push_back(std::make_unique<Orb>(mra));
        std::vector<std::pair<double, Orb *>> terms;
        for (int b = 0; b < N; b++) terms.push_back({R(b, j), o[b].get()});
        lincomb_orb(prec, *nw[j], terms);
        normalize(*nw[j]);
    }
    o = std::move(nw);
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
    if (N > 2) MSG_ABORT("b_qq_gen handles at most two Kramers pairs");
    const double c = bench::light_speed(), M = c * c;
    Printer::init(0);

    BoundingBox<3> box(-4, {-1, -1, -1}, {2, 2, 2}); // [-16,16]^3
    InterpolatingBasis basis(k);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    ABGVOperator<3> D(mra, 0.0, 0.0);
    PoissonOperator Pois(mra, prec);

    RTree V(mra);
    {
        Stage st("project");
        AnalyticFunction<3, double> f([&sys](const Coord<3> &r) { return bench::nuclear_attraction(sys, r); });
        project<3, double>(prec, V, f);
    }

    // ---- start: the common analytic guess embedded as (L, S), then the Loewdin step ----
    std::vector<std::unique_ptr<Orb>> o;
    for (int a = 0; a < N; a++) {
        Stage st("project");
        o.push_back(std::make_unique<Orb>(mra));
        AnalyticFunction<3, Q> fL([&sys, a](const Coord<3> &r) { return bench::embed_2q(bench::start_guess(sys, a, r)).L; });
        AnalyticFunction<3, Q> fS([&sys, a](const Coord<3> &r) { return bench::embed_2q(bench::start_guess(sys, a, r)).S; });
        project<3, Q>(prec, o[a]->L, fL);
        project<3, Q>(prec, o[a]->S, fS);
    }
    {
        double sm = 0.0;
        lowdin(prec, o, mra, &sm);
        std::fprintf(stderr, "start: %d pairs, smallest overlap eigenvalue %.3e\n", N, sm);
    }

    std::vector<double> eps(N);
    for (int a = 0; a < N; a++) eps[a] = bench::start_energy(sys, a);
    bench::Convergence conv_test(prec);
    double etot = 0.0, etot_old = 0.0, update = 0.0;
    int iters = 0, nn = 0;
    long sz = 0;
    bool conv = false, diverged = false;
    int nn_first = 0;
    bench::mark_setup_done();
    for (int it = 0; it < maxit; it++) {
        // ---- Coulomb: direct potentials C[n_a] and the transition potential C[conj(Q_1) Q_0] (one quaternion Poisson solve) ----
        std::vector<std::unique_ptr<RTree>> n(N), Cd(N);
        std::array<std::unique_ptr<QTree>, 2> CX;
        {
            Stage st("poisson");
            for (int a = 0; a < N and not hl; a++) {
                n[a] = std::make_unique<RTree>(mra);
                { e123::Tm tm("t_form_s"); mv::dot_density_qq(prec, *n[a], o[a]->L, o[a]->S, o[a]->L, o[a]->S); }
                Cd[a] = std::make_unique<RTree>(mra);
                { e123::Tm tm("t_solve_s"); apply(prec, *Cd[a], Pois, *n[a]); }
                if (e123::on()) { e123::note("dens_nodes", a, n[a]->getNNodes()); e123::note("pot_nodes", a, Cd[a]->getNNodes()); }
            }
            if (N == 2) {
                QTree pd(mra);
                { e123::Tm tm("t_form_s"); mv::pair_density_qq(prec, pd, o[1]->L, o[1]->S, o[0]->L, o[0]->S); } // conj(Q_1) Q_0
                CX[0] = std::make_unique<QTree>(mra);
                { e123::Tm tm("t_solve_s"); apply(prec, *CX[0], Pois, pd); }
                if (e123::on()) { e123::note("pd_nodes", 0, pd.getNNodes()); e123::note("pot_nodes", 10, CX[0]->getNNodes()); }
                CX[1] = std::make_unique<QTree>(mra); // C[conj(Q_0) Q_1] = conj(C[conj(Q_1) Q_0])
                mv::perm_add<Q>(prec, *CX[1], {{1.0, mv::qq_conj_perm, CX[0].get()}});
            }
        }

        // ---- sources S_i = (V + 2 sum_b C_b - C_i) Q_i - Q_j C[conj(Q_j) Q_i] ----
        std::vector<std::unique_ptr<Orb>> S;
        std::vector<double> Wexp(N, 0.0);
        for (int i = 0; i < N; i++) {
            Stage st("exchange");
            S.push_back(std::make_unique<Orb>(mra));
            RTree Veff(mra);
            {
                FunctionTreeVector<3, double> terms;
                terms.push_back({1.0, &V});
                if (not hl) {
                    terms.push_back({-1.0, Cd[i].get()});
                    for (int b = 0; b < N; b++) terms.push_back({2.0, Cd[b].get()});
                }
                add(prec, Veff, terms);
            }
            QTree locL(mra), locS(mra);
            multiply_real(prec, locL, Veff, o[i]->L);
            multiply_real(prec, locS, Veff, o[i]->S);
            if (N == 2) {
                const int j = 1 - i;
                QTree exL(mra), exS(mra);
                multiply(prec, exL, Q(1.0), o[j]->L, *CX[i]);
                multiply(prec, exS, Q(1.0), o[j]->S, *CX[i]);
                mv::perm_add<Q>(prec, S[i]->L, {{1.0, mv::qq_id_perm, &locL}, {-1.0, mv::qq_id_perm, &exL}});
                mv::perm_add<Q>(prec, S[i]->S, {{1.0, mv::qq_id_perm, &locS}, {-1.0, mv::qq_id_perm, &exS}});
            } else {
                mv::perm_add<Q>(prec, S[i]->L, {{1.0, mv::qq_id_perm, &locL}});
                mv::perm_add<Q>(prec, S[i]->S, {{1.0, mv::qq_id_perm, &locS}});
            }
            // <Q_i| W Q_i> = <Q_i| S_i> - int V n_i
            Wexp[i] = hl ? 0.0 : dot(o[i]->L, S[i]->L)[0] + dot(o[i]->S, S[i]->S)[0] - dot(V, *n[i]);
        }
        Cd.clear();
        CX[0].reset();
        CX[1].reset();

        // ---- Fock matrix F_ab = <Q_a| (h0 + S_b)> (scalar parts), diagonalised by a plane rotation ----
        double F[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
        {
            Stage st("fock");
            for (int b = 0; b < N; b++) {
                Orb h0(mra);
                {
                    Stage sh("h0");
                    mv::apply_dirac_qq(h0.L, h0.S, D, o[b]->L, o[b]->S, M, 0.0, c);
                }
                for (int a = 0; a < N; a++) F[a][b] = ov(*o[a], h0) + dot(o[a]->L, S[b]->L)[0] + dot(o[a]->S, S[b]->S)[0];
            }
        }
        double lam[2] = {F[0][0], F[1][1]}, v1x = 1.0, v1y = 0.0;
        const double asym = (N == 2) ? std::abs(F[0][1] - F[1][0]) : 0.0;
        if (N == 2) {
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
        if (asym > 1.0e-6 * std::max(1.0, std::abs(F[0][0]))) std::fprintf(stderr, "warning: Fock matrix asymmetry %.2e\n", asym);
        const double v2x = -v1y, v2y = v1x;
        std::vector<std::unique_ptr<Orb>> s;
        {
            Stage st("rotate");
            if (N == 2) {
                s.push_back(std::make_unique<Orb>(mra));
                s.push_back(std::make_unique<Orb>(mra));
                lincomb_orb(prec, *s[0], {{v1x, S[0].get()}, {v1y, S[1].get()}});
                lincomb_orb(prec, *s[1], {{v2x, S[0].get()}, {v2y, S[1].get()}});
            } else {
                s = std::move(S);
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
        etot = hl ? sum_eps : 2.0 * sum_eps - sum_W; // E = 2 sum eps_i - sum_i <i|(2J-K)|i>, shifted by the rest energy M per electron
        n.clear();

        // ---- Helmholtz update, the 1/(4 pi) of the kernel and the factor -1/c^2 folded into the fused Dirac operator ----
        std::vector<std::unique_ptr<Orb>> nw;
        for (int j = 0; j < N; j++) {
            const double ee = std::min(eps[j], -0.1); // safeguard: a positive trial eigenvalue early on must not give a negative mu^2
            const double mu = std::sqrt(-ee * (2.0 * M + ee)) / c;
            HelmholtzOperator H(mra, mu, prec);
            Orb g(mra);
            {
                Stage st("helmholtz");
                apply(prec, g.L, H, s[j]->L);
                apply(prec, g.S, H, s[j]->S);
            }
            s[j].reset();
            nw.push_back(std::make_unique<Orb>(mra));
            {
                Stage st("h0");
                mv::apply_dirac_qq(nw[j]->L, nw[j]->S, D, g.L, g.S, M, M + ee, c, -1.0 / (c * c) / (4.0 * M_PI));
            }
            normalize(*nw[j]);
            Stage sc("crop");
            crop2(*nw[j], prec);
        }
        s.clear();
        double smallest = 0.0;
        {
            Stage st("orthonormalise");
            lowdin(prec, nw, mra, &smallest);
        }
        {   // update norm: residual of the new representatives against the old ones (scalar overlaps)
            double worst = 0.0;
            for (int i = 0; i < N; i++) {
                double in = 0.0;
                for (int j = 0; j < N; j++) {
                    const double x = ov(*o[j], *nw[i]);
                    in += x * x;
                }
                worst = std::max(worst, std::sqrt(std::max(0.0, 1.0 - in)));
            }
            update = worst;
        }
        o = std::move(nw);
        nn = 0;
        sz = 0;
        for (int a = 0; a < N; a++) { nn += o[a]->nodes(); sz += o[a]->kb(); }
        iters = it + 1;
        bench::iter_log(it, eps, etot, etot - etot_old, update, nn);
        if (e123::on()) {   // L and S tree of every representative
            for (int a = 0; a < N; a++) {
                e123::note("orb_nodes", a * 10 + 0, o[a]->L.getNNodes());
                e123::note("orb_nodes", a * 10 + 1, o[a]->S.getNNodes());
                e123::note("orb_norm2", a * 10 + 0, o[a]->L.getSquareNorm());
                e123::note("orb_norm2", a * 10 + 1, o[a]->S.getSquareNorm());
            }
            e123::flush(it);
        }
        if (it == 0) nn_first = nn;
        // stop cleanly instead of running into memory exhaustion when the iteration blows up (non-finite values, a large update
        // long after the start, or trees growing far beyond the first iterate)
        if (not std::isfinite(etot) or not std::isfinite(update) or (it >= 5 and update > 0.25) or nn > 8 * nn_first) {
            std::fprintf(stderr, "diverged at iteration %d: etot %.6e update %.3e nodes %d (first %d)\n", it, etot, update, nn, nn_first);
            diverged = true;
            break;
        }
        if (conv_test.update(it, eps, etot, not hl, update)) { conv = true; break; }
    }
    for (auto &kv : stage_time) std::printf("STAGE %-14s %8.3f s\n", kv.first.c_str(), kv.second);
    bench::RunRecord rec;
    rec.system = sys.name;
    rec.charge = sys.charge();
    rec.Z = sys.Z;
    rec.type = "2q";
    rec.driver = "b_qq_gen";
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
    rec.status = conv ? "ok" : (diverged ? "diverged" : "fail");
    rec.note = conv ? "" : (diverged ? "diverged" : "maxit");
    bench::write_row_v3(rec);
    return 0;
}
