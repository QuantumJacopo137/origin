// Be-like (and He-like) Dirac-Coulomb Hartree-Fock on ONE FunctionTree<3, Biquaternion> per Kramers pair, optimised pieces ("1H").
// Closed shell, N representatives U_a (NPAIR, default 2: 1s^2 2s^2); the partner T U_a is never stored.
// Built only from src/mv: perm_add (lazy permutations), dot_density, pair_density, module_product, hdot/Lowdin/canonicalize.
//   S_i = (V + 2 sum_b C[n_b] - C[n_i]) U_i - sum_{b != i} U_b (x) C[k(U_b, U_i)]       (theory_hestenes.md section 6)
// SYSTEM=hgh: HgH with 4 electrons (Z is the metal charge, normally 80) with the H nucleus at z = 3.337 bohr; Be-like start guess on the metal.
// SAVE_TREES=<dir> writes the final representatives (Biquaternion trees) as <dir>/<system>_U<a>.tree (FunctionTree::saveTree).
// Usage: b_mv2_belike Z prec k maxit        env: NPAIR=1|2|3  ROT_TEST=<iteration>  FUSED=1 (fused Dirac operator)  STAGE_LOG=1
//   PACKING=biquat: biquaternion packing (physical i = central I, "1B"/"1Bf" in the result rows) instead of the default Hestenes packing ("1H"/"1Hf");
//   the start guess is projected on the large column, X -> (X + beta X)/2 (the scalar guess is a large small component in that packing).
#include "HestenesCommon.h"

#include "mv/biquat.h"

#include <algorithm>
#include <cstdlib>
#include <random>
#include <string>
#include <type_traits>

using namespace hbench;

// LiH: Li (Z=3) at the origin, H (Z=1) at z = 3.015 bohr, finite Gaussian nuclei (same potential as b_mv_lih.cpp). Total E = shifted electronic E + 3/3.015.
static inline double rLi(const Coord<3> &r) { return std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]); }
static double g_zH = 3.015; // position of the H nucleus on the z axis (3.337 for SYSTEM=hgh)
static inline double rH(const Coord<3> &r) { return std::sqrt(r[0] * r[0] + r[1] * r[1] + (r[2] - g_zH) * (r[2] - g_zH)); }
static inline double nucg(double Z, double r) {
    const double rms = 2.444 * 1.8897261246e-5; // Li-7 rms charge radius, assumed; H from the table
    const double zeta = (Z > 2.5 && Z < 3.5) ? 1.5 / (rms * rms) : bench::nuclear_zeta(Z);
    const double sz = std::sqrt(zeta);
    return (r < 1e-12) ? -Z * 2.0 * sz / std::sqrt(M_PI) : -Z * std::erf(sz * r) / r;
}

template <class Pk> static int run(int argc, char **argv) {
    const bool is_hestenes = std::is_same<Pk, hs::HestenesPacking>::value;
    const double Z = (argc > 1) ? std::atof(argv[1]) : 4.0;
    const double prec = (argc > 2) ? std::atof(argv[2]) : 1.0e-3;
    const int k = (argc > 3) ? std::atoi(argv[3]) : 7;
    const int maxit = (argc > 4) ? std::atoi(argv[4]) : 25;
    const bool hl = std::getenv("SYSTEM") != nullptr and std::string(std::getenv("SYSTEM")) == "hlike"; // one electron: no electron-electron terms
    const int N = hl ? 1 : (std::getenv("NPAIR") ? std::atoi(std::getenv("NPAIR")) : 2);
    const int rot_it = std::getenv("ROT_TEST") ? std::atoi(std::getenv("ROT_TEST")) : -1;
    const bool lih = std::getenv("SYSTEM") != nullptr and std::string(std::getenv("SYSTEM")) == "lih";
    const bool hgh = std::getenv("SYSTEM") != nullptr and std::string(std::getenv("SYSTEM")) == "hgh";
    if (hgh) g_zH = 3.337;
    const bool fused = std::getenv("FUSED") != nullptr and std::atoi(std::getenv("FUSED")) != 0;
    const double c = 137.035999084, M = c * c;
    Printer::init(0);

    BoundingBox<3> box(-4, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(k);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    ABGVOperator<3> D(mra, 0.0, 0.0);
    PoissonOperator Pois(mra, prec);

    RTree V(mra);
    {
        AnalyticFunction<3, double> f([Z, prec, lih, hgh](const Coord<3> &r) { return lih ? nucg(3.0, rLi(r)) + nucg(1.0, rH(r)) : hgh ? nucg(Z, rLi(r)) + nucg(1.0, rH(r)) : bench::nuc_potential(Z, prec, std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])); });
        project<3, double>(prec, V, f);
    }

    // out = a (h0 + shift) g: fused single pass, or the unfused reference followed by a rescale
    auto dirac = [&](Tree &out, Tree &g, double shift, double a) {
        if (fused) {
            Stage st("h0");
            mv::apply_dirac<Pk>(out, D, g, M, shift, c, a);
        } else {
            apply_h0_plus<Pk>(prec, out, g, D, M, c, shift);
            if (a != 1.0) out.rescale(BQ(a));
        }
    };

    // ---- start: hydrogen-like 1s, 2s (scalar channel only), symmetric Loewdin ----
    std::vector<std::unique_ptr<Tree>> U;
    for (int a = 0; a < N; a++) {
        U.push_back(std::make_unique<Tree>(mra));
        const double zeta = (a == 0) ? (hl ? Z : Z - 0.3) : (Z - 2.05) / (a + 1.0);
        AnalyticFunction<3, BQ> f([zeta, a, lih](const Coord<3> &r) {
            const double rr = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
            if (lih) return BQ(a == 0 ? std::exp(-2.7 * rLi(r)) : std::exp(-0.7 * rLi(r)) + 0.5 * std::exp(-1.0 * rH(r)));
            return BQ(a == 0 ? std::exp(-zeta * rr) : (1.0 - zeta * rr) * std::exp(-zeta * rr));
        });
        project<3, BQ>(prec, *U[a], f);
        if constexpr (not std::is_same<Pk, hs::HestenesPacking>::value) { // large-column projector L: X -> (X + beta X) / 2
            auto Lx = std::make_unique<Tree>(mra);
            mv::perm_add<BQ>(prec, *Lx, {{0.5, Pk::id_perm, U[a].get()}, {0.5, Pk::beta_perm, U[a].get()}});
            U[a] = std::move(Lx);
        }
    }
    auto ptrs = [](std::vector<std::unique_ptr<Tree>> &v) {
        std::vector<Tree *> p;
        for (auto &t : v) p.push_back(t.get());
        return p;
    };
    auto orthonormalise = [&](std::vector<std::unique_ptr<Tree>> &v, double *smallest) {
        const Eigen::MatrixXcd C = mv::lowdin_columns<Pk>(ptrs(v), smallest);
        std::vector<std::unique_ptr<Tree>> nw;
        mv::rotate_representatives<Pk>(prec, ptrs(v), C, nw);
        for (int a = 0; a < static_cast<int>(v.size()); a++) {
            nw[a]->rescale(BQ(1.0 / std::sqrt(nw[a]->getSquareNorm())));
            v[a] = std::move(nw[a]);
        }
    };
    { double sm = 0.0; orthonormalise(U, &sm); std::fprintf(stderr, "start: %d pairs, smallest overlap eigenvalue %.3e\n", N, sm); }

    std::vector<double> eps(N), eps_old(N, 1e9);
    for (int a = 0; a < N; a++) eps[a] = lih ? (a == 0 ? -4.5 : -0.3) : -0.5 * Z * Z / ((a + 1.0) * (a + 1.0));
    double etot = 0.0, etot_old = 0.0;
    int iters = 0, nn = 0;
    long sz = 0;
    bool conv = false;
    int ok_cnt = 0;
    const double cpu_total0 = cpu_now();
    for (int it = 0; it < maxit; it++) {
        const auto t_it = std::chrono::steady_clock::now();
        const double cpu0 = cpu_now();

        // ---- Coulomb: direct densities (real) and pair densities of the off-diagonal pairs (4 channels, one Poisson each) ----
        std::vector<std::unique_ptr<RTree>> n(N), Cd(N);
        std::vector<std::vector<std::unique_ptr<QTree>>> Ck(N);
        {
            Stage st("poisson");
            for (int a = 0; a < N and not hl; a++) {
                n[a] = std::make_unique<RTree>(mra);
                mv::dot_density(prec, *n[a], *U[a], *U[a]);
                Cd[a] = std::make_unique<RTree>(mra);
                apply(prec, *Cd[a], Pois, *n[a]);
            }
            for (int a = 0; a < N; a++) {
                Ck[a].resize(N);
                for (int b = a + 1; b < N; b++) {
                    QTree pd(mra);
                    mv::pair_density<Pk>(prec, pd, *U[a], *U[b]);
                    Ck[a][b] = std::make_unique<QTree>(mra);
                    apply(prec, *Ck[a][b], Pois, pd);
                }
            }
        }

        // ---- sources S_i = (V + J - C_i) U_i - sum_{b != i} U_b (x) C[k(U_b, U_i)] ----
        std::vector<std::unique_ptr<Tree>> S(N);
        std::vector<double> Wexp(N, 0.0);
        for (int i = 0; i < N; i++) {
            S[i] = std::make_unique<Tree>(mra);
            Stage st("exchange");
            RTree Veff(mra);
            {
                std::vector<std::pair<double, RTree *>> terms = {{1.0, &V}, {-1.0, Cd[i].get()}};
                for (int b = 0; b < N; b++) terms.push_back({2.0, Cd[b].get()});
                if (hl) terms = {{1.0, &V}};
                lincomb_real(prec, Veff, terms);
            }
            Tree loc(mra);
            multiply_real(prec, loc, Veff, *U[i]);
            std::vector<std::unique_ptr<Tree>> E;
            for (int b = 0; b < N; b++) {
                if (b == i) continue;
                E.push_back(std::make_unique<Tree>(mra));
                // C[k(U_b, U_i)]: stored for b < i, the conjugate of C[k(U_i, U_b)] for b > i
                if (b < i) mv::module_product<Pk>(prec, *E.back(), *U[b], *Ck[b][i], false);
                else mv::module_product<Pk>(prec, *E.back(), *U[b], *Ck[i][b], true);
            }
            std::vector<mv::PermTerm<BQ>> terms = {{1.0, Pk::id_perm, &loc}};
            for (auto &e : E) terms.push_back({-1.0, Pk::id_perm, e.get()});
            mv::perm_add<BQ>(prec, *S[i], terms);
            // <U_i| W U_i> = <U_i| S_i> - int V n_i
            Wexp[i] = hl ? 0.0 : dot(*U[i], *S[i])[0] - dot(V, *n[i]);
        }
        Cd.clear(); Ck.clear();

        // ---- Fock matrix in the expanded Kramers basis: h(U_a, (h0 + S) U_b), h(T U_a, ...) ----
        Eigen::MatrixXcd Zm(N, N), Wm(N, N);
        {
            Stage st("fock");
            for (int b = 0; b < N; b++) {
                Tree h0U(mra);
                dirac(h0U, *U[b], 0.0, 1.0);
                for (int a = 0; a < N; a++) {
                    const mv::ZW r1 = mv::hdot<Pk>(*U[a], h0U), r2 = mv::hdot<Pk>(*U[a], *S[b]);
                    Zm(a, b) = r1.z + r2.z;
                    Wm(a, b) = r1.w + r2.w;
                }
            }
        }
        const Eigen::MatrixXcd F = mv::expand_blocks(Zm, Wm);
        const double asym = (F - F.adjoint()).cwiseAbs().maxCoeff();
        const mv::Canonical can = mv::canonicalize(F);

        std::vector<std::unique_ptr<Tree>> s;
        {
            Stage st("rotate");
            mv::rotate_representatives<Pk>(prec, ptrs(S), can.C, s);
        }
        S.clear();
        eps_old = eps;
        double sum_eps = 0.0, sum_W = 0.0;
        for (int j = 0; j < N; j++) { eps[j] = can.eps[j] - M; sum_eps += eps[j]; }
        for (int i = 0; i < N; i++) sum_W += Wexp[i];
        etot_old = etot;
        etot = hl ? sum_eps : 2.0 * sum_eps - sum_W;
        n.clear();

        // ---- Helmholtz update ----
        std::vector<std::unique_ptr<Tree>> nw;
        for (int j = 0; j < N; j++) {
            const double ee = std::min(eps[j], -0.1); // safeguard (as in b_mv_lih): a positive trial eigenvalue early on must not give a negative mu^2
            const double mu = std::sqrt(-ee * (2.0 * M + ee)) / c;
            HelmholtzOperator H(mra, mu, prec);
            Tree g(mra);
            {
                Stage st("helmholtz");
                apply(prec, g, H, *s[j]);
                if (not fused) g.rescale(BQ(1.0 / (4.0 * M_PI)));
            }
            s[j].reset();
            nw.push_back(std::make_unique<Tree>(mra));
            dirac(*nw[j], g, M + ee, -1.0 / (c * c) * (fused ? 1.0 / (4.0 * M_PI) : 1.0)); // fused: the 1/(4 pi) of the kernel is folded in
            nw[j]->rescale(BQ(1.0 / std::sqrt(nw[j]->getSquareNorm())));
            { Stage st("crop"); nw[j]->crop(prec, 1.0, false); }
        }
        s.clear();
        double smallest = 0.0;
        {
            Stage st("orthonormalise");
            orthonormalise(nw, &smallest);
        }
        if (it == rot_it) { // random quaternion-unitary rotation of the pair space: the SCF must not notice
            std::mt19937 rng(2024);
            std::normal_distribution<double> d(0.0, 1.0);
            Eigen::MatrixXcd Zr(N, N), Wr(N, N);
            for (int a = 0; a < N; a++) for (int b = 0; b < N; b++) { Zr(a, b) = {d(rng), d(rng)}; Wr(a, b) = {d(rng), d(rng)}; }
            const Eigen::MatrixXcd A = mv::expand_blocks(Zr, Wr);
            Eigen::MatrixXcd Uq = A * mv::inverse_sqrt(A.adjoint() * A);
            Eigen::MatrixXcd C(2 * N, N);
            for (int j = 0; j < N; j++) C.col(j) = Uq.col(2 * j);
            std::vector<std::unique_ptr<Tree>> rot;
            mv::rotate_representatives<Pk>(prec, ptrs(nw), C, rot);
            for (int a = 0; a < N; a++) nw[a] = std::move(rot[a]);
            std::fprintf(stderr, "ROT_TEST: rotated the %d pairs at iteration %d\n", N, it);
        }
        U = std::move(nw);

        nn = 0; sz = 0;
        for (int a = 0; a < N; a++) { nn += U[a]->getNNodes(); sz += static_cast<long>(U[a]->getSizeNodes()); }
        iters = it + 1;
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_it).count(), cpu = cpu_now() - cpu0;
        std::printf("it %2d  eps =", it);
        for (int j = 0; j < N; j++) std::printf(" %.6f", eps[j]);
        std::printf("  E = %.6f  dE = %.2e  (Fock asym %.1e, min S eig %.2e)  nodes = %d\n", etot, etot - etot_old, asym, smallest, nn);
        std::printf("ITER %d  wall %.1f s  cpu %.1f s  stored %.0f MB  peakRSS %.0f MB\n", it, wall, cpu, sz / 1024.0, peak_mb());
        std::fflush(stdout);
        bool small = std::abs(etot - etot_old) < 0.01 * prec * std::abs(etot);
        for (int j = 0; j < N; j++) small = small and std::abs(eps[j] - eps_old[j]) < 0.01 * prec * std::abs(eps[j]);
        ok_cnt = small ? ok_cnt + 1 : 0;
        if (ok_cnt >= 2 and it > 2) { conv = true; break; }
    }
    if (const char *sd = std::getenv("SAVE_TREES")) {
        const std::string tag = lih ? "lih" : (hgh ? "hgh" : "belike");
        for (int a = 0; a < N; a++) U[a]->saveTree(std::string(sd) + "/" + tag + "_U" + std::to_string(a) + ".tree");
        std::fprintf(stderr, "saved %d trees to %s (%s)\n", N, sd, tag.c_str());
    }
    std::printf("RESULT MV2%s-%s Z=%g prec=%g k=%d N=%d  eps1s=%.8f eps2s=%.8f Etot(shifted)=%.8f  nodes=%d  sizeKB=%ld  cpu=%.1f s  peakRSS=%.0f MB  %s\n", is_hestenes ? "" : "B", lih ? "LiH" : (hgh ? "HgH" : "Be"), Z, prec, k, N, eps[0], N > 1 ? eps[1] : 0.0, etot, nn, sz, cpu_now() - cpu_total0, peak_mb(), conv ? "converged" : "NOT converged");
    for (auto &kv : stage_time) std::printf("STAGE %-14s %8.3f s\n", kv.first.c_str(), kv.second);
    bench::write_row(lih ? "lih" : hgh ? "hgh" : (hl ? "hlike" : (N == 1 ? "helike" : "belike")), (std::string(Pk::label) + (fused ? "f" : "")).c_str(), Z, prec, k, iters, eps[0], etot, nn, sz, conv ? "ok" : "fail", conv ? "" : "maxit");
    return 0;
}

int main(int argc, char **argv) {
    const char *pk = std::getenv("PACKING");
    if (pk != nullptr and std::string(pk) == "biquat") return run<mv::biquat::BiquatPacking>(argc, argv);
    if (pk != nullptr and std::string(pk) != "" and std::string(pk) != "hestenes") MSG_ABORT("PACKING must be biquat or hestenes");
    return run<hs::HestenesPacking>(argc, argv);
}
