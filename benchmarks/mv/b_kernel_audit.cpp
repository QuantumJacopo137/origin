// S8: per-point operation audit. Same operations on random data in three layouts (4c complex, 2q quaternion pair, 1bq biquaternion),
// results compared through the exact signed-permutation bridge, then timed (ns per point, single thread). No trees.
#include "mv/Multivector.h"
#include <chrono>
#include <complex>
#include <cstdio>
#include <random>
#include <vector>
using namespace mrcpp;
using BQ = mv::Biquaternion;
using QT = mv::Quaternion;
using cd = std::complex<double>;
struct S4 { cd z[4]; };
struct S2 { QT L, S; };

// bridge 1bq -> 4c (design 1.3): phi0 = ch0 - i ch4, phi1 = -ch5 - i ch6, phi2 = ch3 - i ch7, phi3 = ch1 + i ch2
static S4 to4(const BQ &m) { return {{cd(m[0], -m[4]), cd(-m[5], -m[6]), cd(m[3], -m[7]), cd(m[1], m[2])}}; }
// 1bq -> 2q: q_L = (ch0, -ch6, ch5, -ch4), q_S = (ch3, ch2, -ch1, -ch7) in the Even30 order (1, e12, e13, e23)
static S2 to2(const BQ &m) { S2 s; s.L[0] = m[0]; s.L[1] = -m[6]; s.L[2] = m[5]; s.L[3] = -m[4]; s.S[0] = m[3]; s.S[1] = m[2]; s.S[2] = -m[1]; s.S[3] = -m[7]; return s; }

// partial product: only the output channels listed in `out` (output-masked), table built once
struct Partial {
    struct T { int i, j, k, s; };
    std::vector<T> t;
    Partial(std::vector<int> out) {
        using A = mv::Even13;
        for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) {
            auto pr = mv::blade_product(A::blades[i], A::blades[j], A::p, A::q);
            int k = A::index_of(pr.mask);
            for (int o : out) if (o == k) t.push_back({i, j, k, pr.sign});
        }
    }
    void mul(const BQ &a, const BQ &b, BQ &r) const { for (auto &x : t) r[x.k] += x.s * a[x.i] * b[x.j]; }
};

template <class F> static double timeit(F f, int N, int reps = 12) {
    double best = 1e30;
    for (int r = 0; r < reps; r++) {
        auto t0 = std::chrono::steady_clock::now();
        f();
        double d = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (d < best) best = d;
    }
    return best / N * 1e9;
}

int main() {
    const int N = 1 << 20;
    std::mt19937 g(7);
    std::normal_distribution<double> nd;
    std::vector<BQ> A(N), B(N);
    for (auto &m : A) for (int i = 0; i < 8; i++) m[i] = nd(g);
    for (auto &m : B) for (int i = 0; i < 8; i++) m[i] = nd(g);
    std::vector<S4> A4(N), B4(N);
    std::vector<S2> A2(N), B2(N);
    for (int n = 0; n < N; n++) { A4[n] = to4(A[n]); B4[n] = to4(B[n]); A2[n] = to2(A[n]); B2[n] = to2(B[n]); }
    std::vector<double> V(N);
    for (auto &v : V) v = nd(g);
    Partial pj({0, 1, 2, 3});
    volatile double sink = 0;

    // ---- correctness through the bridge (first 1000 points)
    double e_rho = 0, e_j = 0, e_X = 0, e_V = 0;
    for (int n = 0; n < 1000; n++) {
        // rho
        double r4 = 0; for (auto &z : A4[n].z) r4 += std::norm(z);
        BQ full = A[n] * mv::conj(A[n]);
        double r2 = mv::norm2(A2[n].L) + mv::norm2(A2[n].S);
        e_rho = std::max(e_rho, std::max(std::abs(r4 - full[0]), std::abs(r2 - full[0])));
        // current (x) 4c vs 1bq channel g01 (sign included by construction of the bridge)
        auto &p = A4[n].z;
        double jx = 2 * std::real(std::conj(p[0]) * p[3] + std::conj(p[1]) * p[2]);
        e_j = std::max(e_j, std::abs(jx - full[1]));
        BQ part; pj.mul(A[n], mv::conj(A[n]), part);
        e_j = std::max(e_j, std::abs(part[1] - full[1]) + std::abs(part[0] - full[0]));
        // pair overlap X = qL^dag uL + qS^dag uS in 2q  vs  4c sum conj(p_a) u_a   (complex part)
        QT X = mv::conj(A2[n].L) * B2[n].L + mv::conj(A2[n].S) * B2[n].S;
        cd t4 = 0; for (int a = 0; a < 4; a++) t4 += std::conj(A4[n].z[a]) * B4[n].z[a];
        // quaternion (a,b,c,d) = (X0, X3, -X2, -X1): complex part a + i b
        e_X = std::max(e_X, std::abs(cd(X[0], X[3]) - t4));
        // V * psi
        BQ vp = V[n] * A[n];
        S4 v4; for (int a = 0; a < 4; a++) v4.z[a] = V[n] * A4[n].z[a];
        S4 tb = to4(vp); for (int a = 0; a < 4; a++) e_V = std::max(e_V, std::abs(v4.z[a] - tb.z[a]));
    }
    std::printf("bridge check (max abs difference over 1000 random points): rho %.1e   rho+current %.1e   pair overlap (2q vs 4c) %.1e   V*psi %.1e\n", e_rho, e_j, e_X, e_V);

    std::printf("%-44s %8s %8s %8s %8s\n", "kernel (ns per point, 1 thread)", "4c", "2q", "1bq", "1bq min.");
    auto row = [&](const char *name, double a, double b, double c, double d) {
        auto f = [](double x) { static char buf[4][16]; static int i = 0; i = (i + 1) % 4; if (x < 0) std::snprintf(buf[i], 16, "-"); else std::snprintf(buf[i], 16, "%.2f", x); return buf[i]; };
        std::printf("%-44s %8s %8s %8s %8s\n", name, f(a), f(b), f(c), f(d));
    };
    // density
    double t4 = timeit([&] { double s = 0; for (int n = 0; n < N; n++) { double r = 0; for (auto &z : A4[n].z) r += std::norm(z); s += r; } sink = s; }, N);
    double t2 = timeit([&] { double s = 0; for (int n = 0; n < N; n++) s += mv::norm2(A2[n].L) + mv::norm2(A2[n].S); sink = s; }, N);
    double tb = timeit([&] { double s = 0; for (int n = 0; n < N; n++) { BQ f = A[n] * mv::conj(A[n]); s += f[0]; } sink = s; }, N);
    double tm = timeit([&] { double s = 0; for (int n = 0; n < N; n++) s += mv::norm2(A[n]); sink = s; }, N);
    row("density rho (today's 1bq = full product)", t4, t2, tb, tm);
    // density + 3 currents
    t4 = timeit([&] { double s = 0; for (int n = 0; n < N; n++) { auto &p = A4[n].z; double r = 0; for (auto &z : p) r += std::norm(z);
        double jx = 2 * std::real(std::conj(p[0]) * p[3] + std::conj(p[1]) * p[2]);
        double jy = 2 * (std::imag(std::conj(p[0]) * p[3]) - std::imag(std::conj(p[1]) * p[2]));
        double jz = 2 * std::real(std::conj(p[0]) * p[2] - std::conj(p[1]) * p[3]); s += r + jx + jy + jz; } sink = s; }, N);
    tb = timeit([&] { double s = 0; for (int n = 0; n < N; n++) { BQ f = A[n] * mv::conj(A[n]); s += f[0] + f[1] + f[2] + f[3]; } sink = s; }, N);
    tm = timeit([&] { double s = 0; for (int n = 0; n < N; n++) { BQ f; pj.mul(A[n], mv::conj(A[n]), f); s += f[0] + f[1] + f[2] + f[3]; } sink = s; }, N);
    row("density + 3 current components", t4, -1, tb, tm);
    // pair overlap (one partner pair): 2q quaternion X vs 4c complex transition densities (p and Tp: 2 sums) vs 1bq two P_B
    t4 = timeit([&] { double s = 0; for (int n = 0; n < N; n++) { cd t = 0, u = 0; for (int a = 0; a < 4; a++) { t += std::conj(A4[n].z[a]) * B4[n].z[a]; } 
        cd Tb[4] = {-std::conj(B4[n].z[1]), std::conj(B4[n].z[0]), -std::conj(B4[n].z[3]), std::conj(B4[n].z[2])};
        for (int a = 0; a < 4; a++) u += std::conj(A4[n].z[a]) * Tb[a]; s += std::real(t + u); } sink = s; }, N);
    t2 = timeit([&] { double s = 0; for (int n = 0; n < N; n++) { QT X = mv::conj(A2[n].L) * B2[n].L + mv::conj(A2[n].S) * B2[n].S; s += X[0] + X[1] + X[2] + X[3]; } sink = s; }, N);
    row("Kramers pair overlap X (both pair members)", t4, t2, -1, -1);
    // V * psi
    t4 = timeit([&] { double s = 0; for (int n = 0; n < N; n++) { for (int a = 0; a < 4; a++) { cd z = V[n] * A4[n].z[a]; s += z.real(); } } sink = s; }, N);
    t2 = timeit([&] { double s = 0; for (int n = 0; n < N; n++) { QT l = V[n] * A2[n].L, q = V[n] * A2[n].S; s += l[0] + q[0]; } sink = s; }, N);
    tb = timeit([&] { double s = 0; for (int n = 0; n < N; n++) { BQ f = V[n] * A[n]; s += f[0]; } sink = s; }, N);
    row("real potential times spinor", t4, t2, tb, tb);
    // time reversal
    constexpr auto Tp = mv::sandwich<mv::Even13>(0b0001, 0b1011);
    t4 = timeit([&] { double s = 0; for (int n = 0; n < N; n++) { cd Tb[4] = {-std::conj(A4[n].z[1]), std::conj(A4[n].z[0]), -std::conj(A4[n].z[3]), std::conj(A4[n].z[2])}; s += Tb[0].real() + Tb[3].imag(); } sink = s; }, N);
    t2 = timeit([&] { double s = 0; for (int n = 0; n < N; n++) { QT r; for (int i = 0; i < 4; i++) { static constexpr auto Tq = mv::right_mult<mv::Even30>(0b101, -1); r[Tq.idx[i]] = Tq.sign[i] * A2[n].L[i]; } s += r[0]; } sink = s; }, N);
    tb = timeit([&] { double s = 0; for (int n = 0; n < N; n++) { BQ r; for (int i = 0; i < 8; i++) r[Tp.idx[i]] = Tp.sign[i] * A[n][i]; s += r[0]; } sink = s; }, N);
    row("time reversal T (one orbital)", t4, t2, tb, tb);
    // general geometric product (b a): matrix-vector style generic multiplication of two 8-vectors
    tb = timeit([&] { double s = 0; for (int n = 0; n < N; n++) { BQ f = A[n] * B[n]; s += f[0]; } sink = s; }, N);
    t4 = timeit([&] { double s = 0; for (int n = 0; n < N; n++) { cd z[4]; for (int a = 0; a < 4; a++) z[a] = A4[n].z[a] * B4[n].z[a]; s += z[0].real() + z[3].real(); } sink = s; }, N);
    t2 = timeit([&] { double s = 0; for (int n = 0; n < N; n++) { QT l = A2[n].L * B2[n].L, q = A2[n].S * B2[n].S; s += l[0] + q[0]; } sink = s; }, N);
    row("general product of two full spinors (see note)", t4, t2, tb, -1);
    std::printf("note: the last row compares 4 complex products, 2 quaternion products and one 64-term table product: different mathematical objects (4c has no\n"
                "      single operation equal to the Dirac-Hestenes product); it is shown to size the cost of the general kernel, not to rank layouts.\n");
    return 0;
}
