// Be-like closed shell 1s^2 2s^2 on two quaternion pairs (2q layout): first, very simple SCF to see whether exchange "breaks" the iteration.
// Orbital i = (L_i, S_i), two quaternion trees; one orbital per Kramers pair (the partner is never stored: the 4c layout would store 2 x 4 complex trees per pair).
//   F phi_i = (h0 + V + sum_j (2 C[rho_j] - K_j)) phi_i,    K_j u = Q_j C[Q_j^dagger u],  rho_j = Q_j^dagger Q_j (scalar)
// Kramers savings used here:
//   * one orbital per pair (half the trees of 4c)
//   * the exchange of the pair with itself is C[rho_j] phi_j, so its Poisson solve is the Coulomb one (no extra solve)
//   * the off-diagonal transition density X_10 = Q_1^dagger Q_0 needs ONE Poisson solve; X_01 = X_10^dagger gives C[X_01] = conj(C[X_10]) for free
//   * temporaries are freed as soon as possible (scoped trees), only 2 orbitals + their Fock pieces are alive at once
// Update: rotate the two orbitals to diagonalise the 2x2 Fock matrix, then phi_i <- -c^-2 (h0 + E_i) G_mu_i * S_i, Gram-Schmidt, no KAIN.
// Usage: b_qq_lih Z prec k maxit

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
#include <map>
#include <memory>
#include <sys/resource.h>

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
    ~Stage() { stage_time[name] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
};

static double cpu_now() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_utime.tv_sec + 1e-6 * ru.ru_utime.tv_usec + ru.ru_stime.tv_sec + 1e-6 * ru.ru_stime.tv_usec;
}
static double peak_mb() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss / 1048576.0; // macOS: bytes
}

static void perm_tree(Tree &in, Tree &out, const mv::SignedPerm<N> &P) {
    copy_grid(out, in);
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

static void assign(Tree &dst, Tree &src) {
    dst.clear();
    copy_grid(dst, src);
    copy_func(dst, src);
}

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

struct Orb {
    Tree L, S;
    explicit Orb(const MultiResolutionAnalysis<3> &m) : L(m), S(m) {}
    int nodes() { return L.getNNodes() + S.getNNodes(); }
    long kb() { return (long)L.getSizeNodes() + S.getSizeNodes(); }
};
static double ov(Orb &a, Orb &b) { return dot(a.L, b.L)[0] + dot(a.S, b.S)[0]; }
static void normalize(Orb &a) {
    double n = std::sqrt(a.L.getSquareNorm() + a.S.getSquareNorm());
    a.L.rescale(Q(1.0 / n));
    a.S.rescale(Q(1.0 / n));
}
static void crop2(Orb &a, double prec) { a.L.crop(prec, 1.0, false); a.S.crop(prec, 1.0, false); }

// (h0 + shiftE) applied to (gL, gS)
static void h0_plus(double prec, Orb &out, Orb &g, ABGVOperator<3> &D, double M, double c, double shiftE) {
    std::array<std::unique_ptr<Tree>, 3> dL, dS;
    derivs(g.L, D, dL);
    derivs(g.S, D, dS);
    Stage st("h0");
    apply_row(prec, out.L, M + shiftE, g.L, c, dS);
    apply_row(prec, out.S, shiftE - M, g.S, c, dL);
}


// LiH: Li (Z=3) at the origin, H (Z=1) at z = 3.015 bohr; finite Gaussian nuclei. Total E = shifted electronic E + 3/3.015.
static inline double rLi(const mrcpp::Coord<3> &r) { return std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]); }
static inline double rH(const mrcpp::Coord<3> &r) { return std::sqrt(r[0] * r[0] + r[1] * r[1] + (r[2] - 3.015) * (r[2] - 3.015)); }
static inline double nucg(double Z, double r) { const double rms = 2.444 * 1.8897261246e-5; /* Li-7 rms charge radius, assumed; H and others from the table */ const double zeta = (Z > 2.5 && Z < 3.5) ? 1.5 / (rms * rms) : bench::nuclear_zeta(Z); const double sz = std::sqrt(zeta); return (r < 1e-12) ? -Z * 2.0 * sz / std::sqrt(M_PI) : -Z * std::erf(sz * r) / r; }
static inline double lih_pot(const mrcpp::Coord<3> &r) { return nucg(3.0, rLi(r)) + nucg(1.0, rH(r)); }

int main(int argc, char **argv) {
    const double Z = (argc > 1) ? std::atof(argv[1]) : 4.0;
    const double prec = (argc > 2) ? std::atof(argv[2]) : 1.0e-3;
    const int k = (argc > 3) ? std::atoi(argv[3]) : 7;
    const int maxit = (argc > 4) ? std::atoi(argv[4]) : 25;
    const double c = 137.035999084, M = c * c;
    Printer::init(0);

    BoundingBox<3> box(-4, {-1, -1, -1}, {2, 2, 2}); // [-16,16]^3
    InterpolatingBasis basis(k);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    ABGVOperator<3> D(mra, 0.0, 0.0);
    PoissonOperator Pois(mra, prec);

    FunctionTree<3, double> V(mra);
    { Stage st("project"); AnalyticFunction<3, double> f([&](const Coord<3> &r) { return lih_pot(r); }); project<3, double>(prec, V, f); }

    constexpr auto conjP = [] { mv::SignedPerm<N> P; for (int i = 0; i < N; i++) { Q e; e[i] = 1.0; P.idx[i] = i; P.sign[i] = static_cast<int>(mv::conj(e)[i]); } return P; }();

    // Slater-type start: 1s ~ exp(-(Z-0.3) r), 2s ~ (1 - a r) exp(-a r) with a = (Z - 2.05)/2, small component from kinetic balance q_S = D q_L / (2c)
    std::vector<std::unique_ptr<Orb>> o;
    for (int i = 0; i < 2; i++) o.push_back(std::make_unique<Orb>(mra));
    {
        Stage st("project");
        const double z1 = Z - 0.3, a2 = (Z - 2.05) / 2.0;
        AnalyticFunction<3, Q> f1([z1](const Coord<3> &r) { return Q(std::exp(-2.7 * rLi(r))); });
        AnalyticFunction<3, Q> f2([a2](const Coord<3> &r) { double rr = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]); return Q((std::exp(-0.7 * rLi(r)) + 0.5 * std::exp(-1.0 * rH(r)))); });
        project<3, Q>(prec, o[0]->L, f1);
        project<3, Q>(prec, o[1]->L, f2);
    }
    for (int i = 0; i < 2; i++) {
        std::array<std::unique_ptr<Tree>, 3> d0;
        derivs(o[i]->L, D, d0);
        apply_row(prec, o[i]->S, 0.0, o[i]->L, 1.0 / (2.0 * c), d0);
    }
    normalize(*o[0]);
    { double s = ov(*o[0], *o[1]); Tree t(mra); lincomb(prec, t, {{1.0, &o[1]->L}, {-s, &o[0]->L}}); assign(o[1]->L, t); Tree u(mra); lincomb(prec, u, {{1.0, &o[1]->S}, {-s, &o[0]->S}}); assign(o[1]->S, u); }
    normalize(*o[1]);
    std::fprintf(stderr, "start: nodes 1s %d  2s %d  overlap %.2e\n", o[0]->nodes(), o[1]->nodes(), ov(*o[0], *o[1]));

    double eps[2] = {-4.5, -0.3}, eps_old[2] = {1e9, 1e9}, etot = 0.0, etot_old = 0.0;
    int iters = 0, nn = 0;
    long sz = 0;
    bool conv = false;
    double cpu_total0 = cpu_now();
    for (int it = 0; it < maxit; it++) {
        auto t_it = std::chrono::steady_clock::now();
        const double cpu0 = cpu_now();
        // ---- Coulomb potentials C[rho_j] (scalar quaternion trees) and the single off-diagonal transition potential C[Q_1^dagger Q_0]
        std::array<std::unique_ptr<Tree>, 2> C;
        for (int j = 0; j < 2; j++) {
            Stage st("poisson");
            Tree dL(mra), dS(mra), XL(mra), XS(mra), X(mra);
            perm_tree(o[j]->L, dL, conjP);
            perm_tree(o[j]->S, dS, conjP);
            multiply(prec, XL, Q(1.0), dL, o[j]->L);
            multiply(prec, XS, Q(1.0), dS, o[j]->S);
            lincomb(prec, X, {{1.0, &XL}, {1.0, &XS}});
            C[j] = std::make_unique<Tree>(mra);
            apply(prec, *C[j], Pois, X);
        }
        std::array<std::unique_ptr<Tree>, 2> CX; // CX[i] = C[Q_j^dagger Q_i], j != i
        {
            Stage st("poisson");
            Tree dL(mra), dS(mra), XL(mra), XS(mra), X(mra);
            perm_tree(o[1]->L, dL, conjP);
            perm_tree(o[1]->S, dS, conjP);
            multiply(prec, XL, Q(1.0), dL, o[0]->L);
            multiply(prec, XS, Q(1.0), dS, o[0]->S);
            lincomb(prec, X, {{1.0, &XL}, {1.0, &XS}});
            CX[0] = std::make_unique<Tree>(mra);
            apply(prec, *CX[0], Pois, X);
            CX[1] = std::make_unique<Tree>(mra);
            perm_tree(*CX[0], *CX[1], conjP); // Kramers/Hermitian saving: C[X_01] = conj(C[X_10])
        }
        std::array<std::unique_ptr<Tree>, 2> W; // W_i = 2 (C_0 + C_1) - C_i
        { Stage st("fockpot"); W[0] = std::make_unique<Tree>(mra); W[1] = std::make_unique<Tree>(mra); lincomb(prec, *W[0], {{1.0, C[0].get()}, {2.0, C[1].get()}}); lincomb(prec, *W[1], {{2.0, C[0].get()}, {1.0, C[1].get()}}); }
        C[0].reset(); C[1].reset();

        // ---- S_i = (V + 2J - K) phi_i, T_i = (h0 + V + 2J - K) phi_i
        std::vector<std::unique_ptr<Orb>> S, T;
        double Wexp = 0.0;
        for (int i = 0; i < 2; i++) {
            const int j = 1 - i;
            S.push_back(std::make_unique<Orb>(mra));
            T.push_back(std::make_unique<Orb>(mra));
            Orb Wk(mra);
            {
                Stage st("exchange");
                Tree a(mra), b(mra);
                multiply(prec, a, Q(1.0), *W[i], o[i]->L);
                multiply(prec, b, Q(1.0), o[j]->L, *CX[i]);
                lincomb(prec, Wk.L, {{1.0, &a}, {-1.0, &b}});
                Tree a2(mra), b2(mra);
                multiply(prec, a2, Q(1.0), *W[i], o[i]->S);
                multiply(prec, b2, Q(1.0), o[j]->S, *CX[i]);
                lincomb(prec, Wk.S, {{1.0, &a2}, {-1.0, &b2}});
            }
            Wexp += dot(o[i]->L, Wk.L)[0] + dot(o[i]->S, Wk.S)[0];
            {
                Stage st("product");
                Tree VL(mra), VS(mra);
                multiply_real(prec, VL, V, o[i]->L);
                multiply_real(prec, VS, V, o[i]->S);
                lincomb(prec, S[i]->L, {{1.0, &VL}, {1.0, &Wk.L}});
                lincomb(prec, S[i]->S, {{1.0, &VS}, {1.0, &Wk.S}});
            }
            {
                std::array<std::unique_ptr<Tree>, 3> dpL, dpS;
                derivs(o[i]->L, D, dpL);
                derivs(o[i]->S, D, dpS);
                Stage st("h0");
                Tree hL(mra), hS(mra);
                apply_row(prec, hL, M, o[i]->L, c, dpS);
                apply_row(prec, hS, -M, o[i]->S, c, dpL);
                lincomb(prec, T[i]->L, {{1.0, &hL}, {1.0, &S[i]->L}});
                lincomb(prec, T[i]->S, {{1.0, &hS}, {1.0, &S[i]->S}});
            }
        }
        W[0].reset(); W[1].reset(); CX[0].reset(); CX[1].reset();

        // ---- 2x2 Fock matrix (scalar parts), diagonalise by rotating the orbitals
        double F[2][2];
        for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) F[a][b] = dot(o[a]->L, T[b]->L)[0] + dot(o[a]->S, T[b]->S)[0];
        const double F01 = 0.5 * (F[0][1] + F[1][0]);
        const double asym = std::abs(F[0][1] - F[1][0]);
        const double mid = 0.5 * (F[0][0] + F[1][1]), rad = std::sqrt(0.25 * (F[0][0] - F[1][1]) * (F[0][0] - F[1][1]) + F01 * F01);
        const double lam[2] = {mid - rad, mid + rad};
        double v1x = 1.0, v1y = 0.0;
        if (std::abs(F01) > 1e-14) { v1x = F01; v1y = lam[0] - F[0][0]; double n = std::hypot(v1x, v1y); v1x /= n; v1y /= n; if (v1x < 0) { v1x = -v1x; v1y = -v1y; } }
        else if (F[0][0] > F[1][1]) { v1x = 0.0; v1y = 1.0; }
        const double v2x = -v1y, v2y = v1x;
        const double theta = std::atan2(v1y, v1x);
        Orb r0(mra), r1(mra), s0(mra), s1(mra);
        {
            Stage st("rotate");
            lincomb(prec, r0.L, {{v1x, &o[0]->L}, {v1y, &o[1]->L}}); lincomb(prec, r0.S, {{v1x, &o[0]->S}, {v1y, &o[1]->S}});
            lincomb(prec, r1.L, {{v2x, &o[0]->L}, {v2y, &o[1]->L}}); lincomb(prec, r1.S, {{v2x, &o[0]->S}, {v2y, &o[1]->S}});
            lincomb(prec, s0.L, {{v1x, &S[0]->L}, {v1y, &S[1]->L}}); lincomb(prec, s0.S, {{v1x, &S[0]->S}, {v1y, &S[1]->S}});
            lincomb(prec, s1.L, {{v2x, &S[0]->L}, {v2y, &S[1]->L}}); lincomb(prec, s1.S, {{v2x, &S[0]->S}, {v2y, &S[1]->S}});
        }
        S.clear(); T.clear();
        eps_old[0] = eps[0]; eps_old[1] = eps[1];
        eps[0] = lam[0] - M; eps[1] = lam[1] - M;
        etot_old = etot;
        etot = 2.0 * (eps[0] + eps[1]) - Wexp; // E = 2 sum eps_i - sum_i <i|(2J-K)|i>, shifted by the rest energy M per electron
        const double nrm_rot = r0.L.getSquareNorm() + r0.S.getSquareNorm();
        (void)nrm_rot;

        // ---- Helmholtz update of both orbitals
        Orb* src[2] = {&s0, &s1};
        std::vector<std::unique_ptr<Orb>> nw;
        for (int i = 0; i < 2; i++) {
            nw.push_back(std::make_unique<Orb>(mra));
            const double mu = std::sqrt(-eps[i] * (2.0 * M + eps[i])) / c;
            HelmholtzOperator H(mra, mu, prec);
            Orb g(mra);
            { Stage st("helmholtz"); apply(prec, g.L, H, src[i]->L); g.L.rescale(Q(1.0 / (4.0 * M_PI))); apply(prec, g.S, H, src[i]->S); g.S.rescale(Q(1.0 / (4.0 * M_PI))); }
            h0_plus(prec, *nw[i], g, D, M, c, M + eps[i]);
            nw[i]->L.rescale(Q(-1.0 / (c * c))); nw[i]->S.rescale(Q(-1.0 / (c * c)));
            normalize(*nw[i]);
            { Stage st("crop"); crop2(*nw[i], prec); }
        }
        // Gram-Schmidt: 1s first, then 2s minus its 1s part
        {
            Stage st("orthonormalise");
            const double s = ov(*nw[0], *nw[1]);
            Tree t(mra), u(mra);
            lincomb(prec, t, {{1.0, &nw[1]->L}, {-s, &nw[0]->L}});
            lincomb(prec, u, {{1.0, &nw[1]->S}, {-s, &nw[0]->S}});
            assign(nw[1]->L, t); assign(nw[1]->S, u);
            normalize(*nw[1]);
        }
        for (int i = 0; i < 2; i++) { assign(o[i]->L, nw[i]->L); assign(o[i]->S, nw[i]->S); }
        nn = o[0]->nodes() + o[1]->nodes();
        sz = o[0]->kb() + o[1]->kb();
        iters = it + 1;
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_it).count(), cpu = cpu_now() - cpu0;
        std::printf("it %2d  eps1s = %.6f  eps2s = %.6f  E = %.6f  dE = %.2e  rot = %.1e (asym %.1e)  nodes = %d (1s %d, 2s %d)\n", it, eps[0], eps[1], etot, etot - etot_old, theta, asym, nn, o[0]->nodes(), o[1]->nodes());
        std::printf("ITER %d  wall %.1f s  cpu %.1f s  stored %.0f MB  peakRSS %.0f MB\n", it, wall, cpu, sz / 1024.0, peak_mb());
        std::fflush(stdout);
        {
            static int ok_cnt = 0;
            const bool small = std::abs(eps[0] - eps_old[0]) < 0.01 * prec * std::abs(eps[0]) and std::abs(eps[1] - eps_old[1]) < 0.01 * prec * std::abs(eps[1]) and std::abs(etot - etot_old) < 0.01 * prec * std::abs(etot);
            ok_cnt = small ? ok_cnt + 1 : 0;
            if (ok_cnt >= 2 and it > 2) { conv = true; break; }
        }
    }
    std::printf("RESULT QQ-LiH Z=%g prec=%g k=%d  eps1s=%.8f eps2s=%.8f Etot(shifted)=%.8f  nodes=%d  sizeKB=%ld  cpu=%.1f s  peakRSS=%.0f MB  %s\n", Z, prec, k, eps[0], eps[1], etot, nn, sz, cpu_now() - cpu_total0, peak_mb(), conv ? "converged" : "NOT converged");
    for (auto &kv : stage_time) std::printf("STAGE %-14s %8.3f s\n", kv.first.c_str(), kv.second);
    bench::write_row("lih", "2q", Z, prec, k, iters, eps[0], etot, nn, sz, conv ? "ok" : "fail", conv ? "" : "maxit");
    return 0;
}
