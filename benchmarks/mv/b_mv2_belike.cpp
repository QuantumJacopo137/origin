// Dirac-Coulomb Hartree-Fock on ONE FunctionTree<3, Biquaternion> per Kramers pair, optimised pieces ("1H", and "1B" with PACKING=biquat). v3 recipe.
// Closed shell, N representatives U_a (SYSTEM sets N); the partner T U_a is never stored.
// Built only from src/mv: perm_add (lazy permutations), dot_density, pair_density, module_product, apply_dirac (fused, default), hdot/Lowdin/canonicalize.
//   S_i = (V + 2 sum_b C[n_b] - C[n_i]) U_i - sum_{b != i} U_b (x) C[k(U_b, U_i)]       (theory_hestenes.md section 6)
// SYSTEM = hlike | helike | belike | lih | hgh | hgh1e (StartGuess.h; legacy: NPAIR=1 with SYSTEM unset gives He-like). Same nuclear model, start guess
// (embedded with Pk::pack), Loewdin step and convergence test (BenchCommon.h) as b4c_cf.cpp and b_qq_gen.cpp.
// SAVE_PACKED=<dir> (packed covariants Pi, plotting only) and SAVE_TREES=<dir> (spinor representatives) write trees and a JSON sidecar for CONVERGED runs only, see save_outputs().
// Usage: b_mv2_belike Z prec k maxit        env: SYSTEM  RESULT_CSV  REPEAT  CLIGHT  FUSED=0 (unfused reference Dirac operator, default 1)  ROT_TEST=<iteration>  STAGE_LOG=1
//   PACKING=biquat: biquaternion packing (physical i = central I, type "1B") instead of the default Hestenes packing ("1H").
#include "HestenesCommon.h"

#include "BenchCommon.h"
#include "E123Trace.h"
#include "Sidecar.h"
#include "StartGuess.h"

#include "mv/KramersGauge.h"
#include "mv/biquat.h"

#include <algorithm>
#include <cstdlib>
#include <random>
#include <string>
#include <type_traits>
#include <unistd.h>

using namespace hbench;

// Saved output, only for CONVERGED runs and after the timing (the row is written first):
//   SAVE_PACKED=<dir>: one packed-covariant tree Pi per Kramers pair (covariant_pack of the gauge-fixed representative, built at PACK_PREC, default 0.1 prec): <stem>_P<a>.tree
//   SAVE_TREES=<dir>:  the representatives as they are (not gauge-fixed; cov_maps fixes the gauge on load): <stem>_U<a>.tree. The Kramers partner is never saved.
// stem = <system>_Z<Z>_p<prec>_c<c>_<type>. Each directory gets one sidecar <stem>.json (settings, energies, status, gauge, files) and one line per kind in manifest.csv.
static std::string wf_stem(const bench::System &sys, double prec, double c, const std::string &type) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s_Z%g_p%g_c%g_%s", sys.name.c_str(), sys.Z, prec, c, type.c_str());
    return buf;
}
static void write_manifest(const std::string &dir, const std::string &stem, const char *kind, const bench::SaveInfo &I, double size_mb, long nodes) {
    const std::string path = dir + "/manifest.csv";
    const bool fresh = (std::FILE *)nullptr == std::fopen(path.c_str(), "r");
    std::FILE *f = std::fopen(path.c_str(), "a");
    if (f == nullptr) return;
    if (fresh) std::fprintf(f, "stem,kind,system,Z,prec,c_light,type,npairs,nodes,size_mb,jz_after,converged,git_hash,run_key\n");
    std::string jz;
    for (size_t a = 0; a < I.gauge.size(); a++) jz += (a ? ";" : "") + std::to_string(I.gauge[a].jz_after);
    const char *rk = std::getenv("RUN_KEY");
    std::fprintf(f, "%s,%s,%s,%g,%g,%.12g,%s,%d,%ld,%.2f,%s,%d,%s,%s\n", stem.c_str(), kind, I.sys->name.c_str(), I.sys->Z, I.prec, I.c, I.type.c_str(), I.sys->N, nodes, size_mb, jz.c_str(), I.converged ? 1 : 0, BENCH_GIT_HASH, rk != nullptr ? rk : "");
    std::fflush(f);
    fsync(fileno(f));
    std::fclose(f);
}
template <class Pk> static void save_outputs(const char *dir_pack, const char *dir_spin, double prec, DerivativeOperator<3> &D, std::vector<std::unique_ptr<Tree>> &U, bench::SaveInfo &I) {
    const std::string stem = wf_stem(*I.sys, I.prec, I.c, I.type);
    const double t0 = bench::wall_seconds();
    if (dir_pack != nullptr) {
        std::vector<Tree *> ptr;
        for (auto &u : U) ptr.push_back(u.get());
        std::vector<std::unique_ptr<Tree>> fixed = mv::fix_kramers_gauge<Pk>(prec, D, ptr, &I.gauge);
        std::vector<std::string> files;
        long nodes = 0;
        double kb = 0.0;
        for (size_t a = 0; a < fixed.size(); a++) {
            Tree Pi(fixed[a]->getMRA());
            mv::covariant_pack<Pk>(I.pack_prec, Pi, *fixed[a]);
            files.push_back(stem + "_P" + std::to_string(a) + ".tree");
            Pi.saveTree(std::string(dir_pack) + "/" + files.back());
            nodes += Pi.getNNodes();
            kb += Pi.getSizeNodes();
        }
        bench::write_sidecar(dir_pack, stem, I, files, {});
        write_manifest(dir_pack, stem, "pack", I, kb / 1024.0, nodes);
        std::fprintf(stderr, "saved %zu packed covariant trees to %s/%s_P*.tree\n", files.size(), dir_pack, stem.c_str());
    }
    if (dir_spin != nullptr) {
        std::vector<std::string> files;
        long nodes = 0;
        double kb = 0.0;
        for (size_t a = 0; a < U.size(); a++) {
            files.push_back(stem + "_U" + std::to_string(a) + ".tree");
            U[a]->saveTree(std::string(dir_spin) + "/" + files.back());
            nodes += U[a]->getNNodes();
            kb += U[a]->getSizeNodes();
        }
        bench::write_sidecar(dir_spin, stem, I, {}, files);
        write_manifest(dir_spin, stem, "spinor", I, kb / 1024.0, nodes);
        std::fprintf(stderr, "saved %zu representatives to %s/%s_U*.tree\n", files.size(), dir_spin, stem.c_str());
    }
    std::printf("PACK_TIME %.2f s\n", bench::wall_seconds() - t0);
    std::fflush(stdout);
}

template <class Pk> static int run(int argc, char **argv) {
    const double Z = (argc > 1) ? std::atof(argv[1]) : 4.0;
    const double prec = (argc > 2) ? std::atof(argv[2]) : 1.0e-3;
    const int k = (argc > 3) ? std::atoi(argv[3]) : 7;
    const int maxit = (argc > 4) ? std::atoi(argv[4]) : 60;
    bench::init_logging();
    const bool legacy_he = std::getenv("SYSTEM") == nullptr and std::getenv("NPAIR") != nullptr and std::atoi(std::getenv("NPAIR")) == 1;
    const bench::System sys = legacy_he ? bench::make_system("helike", Z) : bench::system_from_env(Z);
    const bool hl = not sys.ee; // one electron: no electron-electron terms
    const int N = sys.N;
    const int rot_it = std::getenv("ROT_TEST") ? std::atoi(std::getenv("ROT_TEST")) : -1;
    const bool fused = std::getenv("FUSED") == nullptr or std::atoi(std::getenv("FUSED")) != 0; // v3: the fused Dirac operator is the default
    const double c = bench::light_speed(), M = c * c;
    const std::string type = Pk::label;
    Printer::init(0);

    BoundingBox<3> box(-4, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(k);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    ABGVOperator<3> D(mra, 0.0, 0.0);
    PoissonOperator Pois(mra, prec);

    RTree V(mra);
    {
        AnalyticFunction<3, double> f([&sys](const Coord<3> &r) { return bench::nuclear_attraction(sys, r); });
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

    // ---- start: the common analytic guess (StartGuess.h) embedded with the packing, then the symmetric Loewdin step ----
    std::vector<std::unique_ptr<Tree>> U;
    for (int a = 0; a < N; a++) {
        U.push_back(std::make_unique<Tree>(mra));
        AnalyticFunction<3, BQ> f([&sys, a](const Coord<3> &r) { return bench::embed_biquaternion<Pk>(bench::start_guess(sys, a, r)); });
        project<3, BQ>(prec, *U[a], f);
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
    for (int a = 0; a < N; a++) eps[a] = bench::start_energy(sys, a);
    bench::Convergence conv_test(prec);
    double update = 0.0;
    bench::mark_setup_done();
    double etot = 0.0, etot_old = 0.0;
    int iters = 0, nn = 0;
    long sz = 0;
    bool conv = false;
    for (int it = 0; it < maxit; it++) {

        // ---- Coulomb: direct densities (real) and pair densities of the off-diagonal pairs (4 channels, one Poisson each) ----
        std::vector<std::unique_ptr<RTree>> n(N), Cd(N);
        std::vector<std::vector<std::unique_ptr<QTree>>> Ck(N);
        {
            Stage st("poisson");
            for (int a = 0; a < N and not hl; a++) {
                n[a] = std::make_unique<RTree>(mra);
                { e123::Tm tm("t_form_s"); mv::dot_density(prec, *n[a], *U[a], *U[a]); }
                Cd[a] = std::make_unique<RTree>(mra);
                { e123::Tm tm("t_solve_s"); apply(prec, *Cd[a], Pois, *n[a]); }
                if (e123::on()) { e123::note("dens_nodes", a, n[a]->getNNodes()); e123::note("pot_nodes", a, Cd[a]->getNNodes()); }
            }
            for (int a = 0; a < N; a++) {
                Ck[a].resize(N);
                for (int b = a + 1; b < N; b++) {
                    QTree pd(mra);
                    { e123::Tm tm("t_form_s"); mv::pair_density<Pk>(prec, pd, *U[a], *U[b]); }
                    Ck[a][b] = std::make_unique<QTree>(mra);
                    { e123::Tm tm("t_solve_s"); apply(prec, *Ck[a][b], Pois, pd); }
                    if (e123::on()) { e123::note("pd_nodes", a * 10 + b, pd.getNNodes()); e123::note("pot_nodes", 10 + a * 10 + b, Ck[a][b]->getNNodes()); }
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
        if (asym > 1.0e-6 * std::max(1.0, F.cwiseAbs().maxCoeff())) std::fprintf(stderr, "warning: Fock matrix asymmetry %.2e\n", asym);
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
        {   // update norm: residual of the new representatives against the old ones and their Kramers partners (phase and representative independent)
            double worst = 0.0;
            for (int i = 0; i < N; i++) {
                double in = 0.0;
                for (int j = 0; j < N; j++) {
                    const mv::ZW r = mv::hdot<Pk>(*U[j], *nw[i]);
                    in += std::norm(r.z) + std::norm(r.w);
                }
                worst = std::max(worst, std::sqrt(std::max(0.0, 1.0 - in)));
            }
            update = worst;
        }
        U = std::move(nw);

        nn = 0; sz = 0;
        for (int a = 0; a < N; a++) { nn += U[a]->getNNodes(); sz += static_cast<long>(U[a]->getSizeNodes()); }
        iters = it + 1;
        bench::iter_log(it, eps, etot, etot - etot_old, update, nn);
        if (e123::on()) {   // one tree per representative (the single tree has no separable components)
            for (int a = 0; a < N; a++) {
                e123::note("orb_nodes", a * 10, U[a]->getNNodes());
                e123::note("orb_norm2", a * 10, U[a]->getSquareNorm());
            }
            e123::flush(it);
        }
        if (conv_test.update(it, eps, etot, not hl, update)) { conv = true; break; }
    }
    for (auto &kv : stage_time) std::printf("STAGE %-14s %8.3f s\n", kv.first.c_str(), kv.second);
    bench::RunRecord rec;
    rec.system = sys.name;
    rec.charge = sys.charge();
    rec.Z = sys.Z;
    rec.type = type;
    rec.driver = "b_mv2_belike";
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
    rec.note = conv ? "" : "maxit";
    bench::write_row_v3(rec);
    // saved output: converged runs only, after the row (so the timing is not affected)
    const char *dir_pack = std::getenv("SAVE_PACKED"), *dir_spin = std::getenv("SAVE_TREES");
    if ((dir_pack != nullptr or dir_spin != nullptr) and not conv) std::fprintf(stderr, "run did not converge: nothing saved\n");
    if ((dir_pack != nullptr or dir_spin != nullptr) and conv) {
        bench::SaveInfo I;
        I.sys = &sys;
        I.prec = prec;
        I.pack_prec = std::getenv("PACK_PREC") ? std::atof(std::getenv("PACK_PREC")) : 0.1 * prec;
        I.c = c;
        I.etot = etot;
        I.k = k;
        I.iters = iters;
        I.nodes = static_cast<int>(nn);
        I.type = type;
        I.status = "ok";
        I.converged = true;
        I.eps = eps;
        save_outputs<Pk>(dir_pack, dir_spin, prec, D, U, I);
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *pk = std::getenv("PACKING");
    if (pk != nullptr and std::string(pk) == "biquat") return run<mv::biquat::BiquatPacking>(argc, argv);
    if (pk != nullptr and std::string(pk) != "" and std::string(pk) != "hestenes") MSG_ABORT("PACKING must be biquat or hestenes");
    return run<hs::HestenesPacking>(argc, argv);
}
