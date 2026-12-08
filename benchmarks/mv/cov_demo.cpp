// Bilinear covariants of saved Dirac-Hestenes orbitals (website demo). Loads <dir>/<tag>_U<a>.tree (written by b_mv2_belike with SAVE_TREES),
// computes the eight covariants of DiracSetA (rho, j_k = psi^+ alpha_k psi, psi^+ beta psi, spin density psi^+ Sigma_k psi) in one pass
// per orbital, times it against a chain of eight separate perm_add + dot_density calls, samples slices and a coarse 3D grid, writes JSON.
// Usage: cov_demo <lih|hgh> <tree dir> <out.json> [prec=1e-4] [k=7] [N=2]
#include "HestenesCommon.h"

#include "mv/Covariants.h"

#include <algorithm>
#include <cmath>

#include <cstdlib>
#include <string>

using namespace hbench;

namespace {
struct Grid {
    std::vector<double> x, y, z; // axes
    std::vector<Coord<3>> pts;   // x fastest, then y, then z
};
std::vector<double> axis(double lo, double hi, int n) {
    std::vector<double> a(n);
    for (int i = 0; i < n; i++) a[i] = lo + (hi - lo) * i / (n - 1);
    return a;
}
// sinh-spaced axis on [lo, hi]: spacing grows away from 0, so a core of size ~1e-2 and a far region of size ~1 share one grid
std::vector<double> saxis(double lo, double hi, int n, double a) {
    const double Z0 = std::max(std::abs(lo), std::abs(hi));
    const double tlo = std::asinh(lo / Z0 * std::sinh(a)) / a, thi = std::asinh(hi / Z0 * std::sinh(a)) / a;
    std::vector<double> v(n);
    for (int i = 0; i < n; i++) v[i] = Z0 * std::sinh(a * (tlo + (thi - tlo) * i / (n - 1))) / std::sinh(a);
    return v;
}
Grid make_grid(std::vector<double> x, std::vector<double> y, std::vector<double> z) {
    Grid g{x, y, z, {}};
    for (double zz : z)
        for (double yy : y)
            for (double xx : x) g.pts.push_back({xx, yy, zz});
    return g;
}
void put_array(std::FILE *f, const char *name, const std::vector<double> &v) {
    std::fprintf(f, "\"%s\":[", name);
    for (size_t i = 0; i < v.size(); i++) std::fprintf(f, "%s%.4g", i ? "," : "", v[i]);
    std::fprintf(f, "]");
}
} // namespace

int main(int argc, char **argv) {
    if (argc < 4) MSG_ABORT("usage: cov_demo <lih|hgh> <tree dir> <out.json> [prec] [k] [N]");
    const std::string tag = argv[1], dir = argv[2], outp = argv[3];
    const double prec = (argc > 4) ? std::atof(argv[4]) : 1.0e-4;
    const int k = (argc > 5) ? std::atoi(argv[5]) : 7;
    const int N = (argc > 6) ? std::atoi(argv[6]) : 2;
    Printer::init(0);
    BoundingBox<3> box(-4, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(k);
    MultiResolutionAnalysis<3> mra(box, basis, 25);

    // sampling windows (bohr)
    Grid gxz, gxy, g3;
    double zslice;
    if (tag == "lih") {
        zslice = 0.4;
        gxz = make_grid(axis(-4, 4, 81), {0.0}, axis(-3.5, 6.5, 101));
        gxy = make_grid(axis(-3, 3, 61), axis(-3, 3, 61), {zslice});
        g3 = make_grid(axis(-3.5, 3.5, 36), axis(-3.5, 3.5, 36), axis(-3.0, 6.0, 46));
    } else {
        zslice = 0.01;
        gxz = make_grid(saxis(-1.5, 1.5, 121, 6.0), {0.0}, saxis(-1.2, 4.5, 181, 6.0)); // contains the H nucleus at z = 3.337
        gxy = make_grid(saxis(-1.5, 1.5, 101, 6.0), saxis(-1.5, 1.5, 101, 6.0), {zslice});
        g3 = make_grid(axis(-0.08, 0.08, 36), axis(-0.08, 0.08, 36), axis(-0.08, 0.08, 36));
    }

    // comparison windows: (1) scaled coordinates u = x / R around the heavy nucleus, (2) a window around the H nucleus (z relative to H)
    const std::vector<double> cu = axis(-3.5, 3.5, 61), hu = axis(-2.5, 2.5, 61);
    const double zH = (tag == "lih") ? 3.015 : 3.337;

    using Set = mv::DiracSetA<>;
    std::FILE *f = std::fopen(outp.c_str(), "w");
    if (not f) MSG_ABORT("cannot open output");
    std::fprintf(f, "{\"tag\":\"%s\",\"prec\":%g,\"zslice\":%g,\n", tag.c_str(), prec, zslice);
    std::fprintf(f, "\"grids\":{\"xz\":{");
    put_array(f, "x", gxz.x); std::fprintf(f, ","); put_array(f, "z", gxz.z);
    std::fprintf(f, "},\"xy\":{"); put_array(f, "x", gxy.x); std::fprintf(f, ","); put_array(f, "y", gxy.y);
    std::fprintf(f, "},\"g3\":{"); put_array(f, "x", g3.x); std::fprintf(f, ","); put_array(f, "y", g3.y); std::fprintf(f, ","); put_array(f, "z", g3.z);
    std::fprintf(f, "}},\n\"cmp_u\":["); for (size_t i = 0; i < cu.size(); i++) std::fprintf(f, "%s%.5g", i ? "," : "", cu[i]);
    std::fprintf(f, "],\"hw_u\":["); for (size_t i = 0; i < hu.size(); i++) std::fprintf(f, "%s%.5g", i ? "," : "", hu[i]);
    std::fprintf(f, "],\"zH\":%g,\n\"orbitals\":[\n", zH);

    double t_load = 0, t_cov_wall = 0, t_cov_cpu = 0, t_sample = 0, t_chain_wall = 0, t_chain_cpu = 0;
    for (int a = 0; a < N; a++) {
        const auto tl = std::chrono::steady_clock::now();
        Tree U(mra);
        U.loadTree(dir + "/" + tag + "_U" + std::to_string(a) + ".tree");
        U.mwTransform(BottomUp); // idempotent if already compressed
        U.calcSquareNorm();
        t_load += std::chrono::duration<double>(std::chrono::steady_clock::now() - tl).count();

        // one pass, all 8 covariants
        const auto tc = std::chrono::steady_clock::now();
        const double c0 = cpu_now();
        Tree C(mra);
        mv::covariants<Set>(prec, C, U);
        t_cov_wall += std::chrono::duration<double>(std::chrono::steady_clock::now() - tc).count();
        t_cov_cpu += cpu_now() - c0;

        if (a == 0) { // reference: eight separate permuted-tree + dot_density calls
            constexpr std::array<mv::SignedPerm<8>, 8> M = Set::M;
            const auto tr = std::chrono::steady_clock::now();
            const double r0 = cpu_now();
            double sum = 0.0;
            for (int c = 0; c < 8; c++) {
                RTree d(mra);
                if (c == 0) mv::dot_density(prec, d, U, U);
                else {
                    Tree MU(mra);
                    mv::perm_add<BQ>(prec, MU, {{1.0, M[c], &U}});
                    mv::dot_density(prec, d, U, MU);
                }
                sum += d.getSquareNorm();
            }
            t_chain_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - tr).count();
            t_chain_cpu = cpu_now() - r0;
            std::fprintf(stderr, "chain check (sum of squared norms) %.6e vs one pass %.6e\n", sum, C.getSquareNorm());
        }

        const auto ts = std::chrono::steady_clock::now();
        auto sample = [&](const Grid &g, bool all, std::vector<std::vector<double>> &ch) {
            ch.assign(all ? 8 : 3, std::vector<double>(g.pts.size()));
            for (size_t i = 0; i < g.pts.size(); i++) {
                const BQ v = C.evalf(g.pts[i]);
                if (all) for (int c = 0; c < 8; c++) ch[c][i] = v[c];
                else {
                    ch[0][i] = v[0];
                    ch[1][i] = std::sqrt(v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
                    ch[2][i] = std::sqrt(v[5] * v[5] + v[6] * v[6] + v[7] * v[7]);
                }
            }
        };
        std::vector<std::vector<double>> sxz, sxy, s3;
        sample(gxz, true, sxz); sample(gxy, true, sxy); sample(g3, false, s3);
        t_sample += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();

        // mean radius <r> of rho along the x axis through the heavy nucleus (log grid, trapezoid in ln r): the size scale of the orbital
        double Rm = 0.0;
        {
            double num = 0.0, den = 0.0;
            const int nr = 600;
            const double lo = std::log(1e-4), hi = std::log(8.0), dl = (hi - lo) / (nr - 1);
            for (int i = 0; i < nr; i++) {
                const double r = std::exp(lo + dl * i);
                const double rho = std::max(C.evalf(Coord<3>{r, 0.0, 0.0})[0], 0.0);
                num += rho * r * r * r * r * dl;
                den += rho * r * r * r * dl;
            }
            Rm = num / den;
        }
        std::vector<std::vector<double>> cxz, cxy, hw;
        {
            std::vector<double> sc(cu.size());
            for (size_t i = 0; i < cu.size(); i++) sc[i] = cu[i] * Rm;
            sample(make_grid(sc, {0.0}, sc), true, cxz);
            sample(make_grid(sc, sc, {0.0}), true, cxy);
            std::vector<double> hz(hu.size());
            for (size_t i = 0; i < hu.size(); i++) hz[i] = zH + hu[i];
            sample(make_grid(hu, {0.0}, hz), true, hw);
        }
        static const char *nm[8] = {"rho", "jx", "jy", "jz", "beta", "sx", "sy", "sz"};
        auto emit = [&](const std::vector<std::vector<double>> &ch) {
            std::fprintf(f, "{");
            for (int c = 0; c < 8; c++) { if (c) std::fprintf(f, ","); put_array(f, nm[c], ch[c]); }
            std::fprintf(f, "}");
        };
        std::fprintf(f, "%s{\"index\":%d,\"nodes_orbital\":%d,\"nodes_cov\":%d,\"norm2\":%.8f,\"xz\":{", a ? ",\n" : "", a, U.getNNodes(), C.getNNodes(), U.getSquareNorm());
        for (int c = 0; c < 8; c++) { if (c) std::fprintf(f, ","); put_array(f, nm[c], sxz[c]); }
        std::fprintf(f, "},\"xy\":{");
        for (int c = 0; c < 8; c++) { if (c) std::fprintf(f, ","); put_array(f, nm[c], sxy[c]); }
        std::fprintf(f, "},\"g3\":{"); put_array(f, "rho", s3[0]); std::fprintf(f, ","); put_array(f, "j", s3[1]); std::fprintf(f, ","); put_array(f, "s", s3[2]);
        std::fprintf(f, "},\"R\":%.6g,\"cxz\":", Rm); emit(cxz);
        std::fprintf(f, ",\"cxy\":"); emit(cxy);
        std::fprintf(f, ",\"hw\":"); emit(hw);
        std::fprintf(f, "}");
        std::fprintf(stderr, "orbital %d: mean radius R = %.5g bohr\n", a, Rm);
        std::fprintf(stderr, "orbital %d: nodes %d, covariant tree nodes %d, integral rho = %.6f\n", a, U.getNNodes(), C.getNNodes(), C.integrate()[0]);
    }
    std::fprintf(f, "\n],\n\"timing\":{\"load_s\":%.3f,\"covariants_wall_s\":%.3f,\"covariants_cpu_s\":%.3f,\"chain_wall_s\":%.3f,\"chain_cpu_s\":%.3f,\"sample_s\":%.3f,\"points\":%zu}}\n",
                 t_load, t_cov_wall, t_cov_cpu, t_chain_wall, t_chain_cpu, t_sample, gxz.pts.size() + gxy.pts.size() + g3.pts.size());
    std::fclose(f);
    std::fprintf(stderr, "done: load %.2f s, covariants %.2f s wall (%.2f cpu) for %d orbitals, chain(8 products, orbital 0) %.2f s, sampling %.2f s\n", t_load, t_cov_wall, t_cov_cpu, N, t_chain_wall, t_sample);
    return 0;
}
