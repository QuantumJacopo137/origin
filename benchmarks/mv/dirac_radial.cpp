// Radial Dirac solver for a hydrogen-like 1s1/2 state with the Gaussian finite nucleus of SpinorOps.h (reference energies for the showcase).
// RK4 on t = ln r, outward from inside the nucleus and inward from the decaying tail, bisection on the matching mismatch.
// Usage: dirac_radial Z [Z ...]   prints: Z  eps_finite  eps_point  difference   (shifted energies E - c^2, Hartree)
// With TABLE=1 it also prints the radial functions on the solver grid, one line per point:  TAB Z r g f   with g = P/r, f = Q/r (kappa = -1, same
// sign convention as the equations below, normalised so that the P-Q vector has unit norm at the matching radius). beta(r) = atan(f/g) up to the angular factors.
#include "SpinorOps.h"
#include <cstdio>
#include <array>
#include <cstdlib>
#include <vector>

static const double c = 137.035999084;
static double Zc, zeta;
static double Vn(double r) { double sz = std::sqrt(zeta); return r < 1e-14 ? -Zc * 2 * sz / std::sqrt(M_PI) : -Zc * std::erf(sz * r) / r; }
// d/dt of (P, Q), kappa = -1
static void rhs(double t, double E, const double *y, double *d) {
    double r = std::exp(t), v = Vn(r);
    d[0] = y[0] + r * (E + 2 * c * c - v) * y[1] / c;
    d[1] = -y[1] - r * (E - v) * y[0] / c;
}
static void rk4(double t, double h, double E, double *y) {
    double k1[2], k2[2], k3[2], k4[2], yt[2];
    rhs(t, E, y, k1);
    for (int i = 0; i < 2; i++) yt[i] = y[i] + 0.5 * h * k1[i];
    rhs(t + 0.5 * h, E, yt, k2);
    for (int i = 0; i < 2; i++) yt[i] = y[i] + 0.5 * h * k2[i];
    rhs(t + 0.5 * h, E, yt, k3);
    for (int i = 0; i < 2; i++) yt[i] = y[i] + h * k3[i];
    rhs(t + h, E, yt, k4);
    for (int i = 0; i < 2; i++) y[i] += h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
}
static double mismatch(double E) {
    const double rm = 1.0 / Zc, tm = std::log(rm), h = 2.0e-4;
    // outward
    double r0 = 1.0e-9, t0 = std::log(r0), yo[2] = {r0, -(E - Vn(r0)) * r0 * r0 / (3 * c)};
    int n = (int)std::ceil((tm - t0) / h);
    double hh = (tm - t0) / n;
    for (int i = 0; i < n; i++) rk4(t0 + i * hh, hh, E, yo);
    // inward
    double lam = std::sqrt(-2 * E * (1 + E / (2 * c * c)));
    double rmax = 45.0 / lam + 5.0, tmax = std::log(rmax);
    double yi[2] = {1.0, c * (-lam - 1.0 / rmax) / (E + 2 * c * c - Vn(rmax))};
    n = (int)std::ceil((tmax - tm) / h);
    hh = (tm - tmax) / n;
    for (int i = 0; i < n; i++) { rk4(tmax + i * hh, hh, E, yi); double s = std::fabs(yi[0]) + std::fabs(yi[1]); if (s > 1e100) { yi[0] /= s; yi[1] /= s; } }
    double no = std::hypot(yo[0], yo[1]), ni = std::hypot(yi[0], yi[1]);
    return (yo[0] * yi[1] - yo[1] * yi[0]) / (no * ni);
}
// Radial functions at the eigenvalue E: outward and inward integration, the inward branch scaled to match P at the matching radius
static void print_table(double E) {
    const double rm = 1.0 / Zc, tm = std::log(rm), h = 2.0e-4;
    double r0 = 1.0e-9, t0 = std::log(r0), yo[2] = {r0, -(E - Vn(r0)) * r0 * r0 / (3 * c)};
    int n = (int)std::ceil((tm - t0) / h);
    double hh = (tm - t0) / n;
    std::vector<std::array<double, 3>> out_branch, in_branch;
    for (int i = 0; i < n; i++) { rk4(t0 + i * hh, hh, E, yo); if (i % 50 == 0) out_branch.push_back({std::exp(t0 + (i + 1) * hh), yo[0], yo[1]}); }
    double lam = std::sqrt(-2 * E * (1 + E / (2 * c * c)));
    double rmax = 45.0 / lam + 5.0, tmax = std::log(rmax);
    double yi[2] = {1.0, c * (-lam - 1.0 / rmax) / (E + 2 * c * c - Vn(rmax))};
    n = (int)std::ceil((tmax - tm) / h);
    hh = (tm - tmax) / n;
    for (int i = 0; i < n; i++) { rk4(tmax + i * hh, hh, E, yi); if (i % 50 == 0) in_branch.push_back({std::exp(tmax + (i + 1) * hh), yi[0], yi[1]}); }
    const double scale = yo[0] / yi[0];
    double nrm = std::hypot(yo[0], yo[1]);
    for (auto &p : out_branch) std::printf("TAB %g %.10e %.10e %.10e\n", Zc, p[0], p[1] / nrm / p[0], p[2] / nrm / p[0]);
    for (auto it = in_branch.rbegin(); it != in_branch.rend(); ++it) std::printf("TAB %g %.10e %.10e %.10e\n", Zc, (*it)[0], scale * (*it)[1] / nrm / (*it)[0], scale * (*it)[2] / nrm / (*it)[0]);
}
int main(int argc, char **argv) {
    for (int a = 1; a < argc; a++) {
        Zc = std::atof(argv[a]);
        zeta = mrcpp::bench::nuclear_zeta(Zc);
        if (std::getenv("POINT")) zeta = 1e30;
        double Ept = mrcpp::bench::dirac_1s_shifted(Zc, c);
        double lo = Ept * 1.0000001 - 1e-3 * std::fabs(Ept), hi = Ept * 0.9; // eps_finite lies above (less bound than) the point value
        // find a sign change by scanning
        const int ns = 400;
        double prev = mismatch(lo), pe = lo, a1 = 0, b1 = 0;
        for (int i = 1; i <= ns; i++) {
            double e = lo + (hi - lo) * i / ns, m = mismatch(e);
            if (m * prev < 0) { a1 = pe; b1 = e; break; }
            prev = m; pe = e;
        }
        if (b1 == 0) { std::printf("%g  no bracket\n", Zc); continue; }
        double fa = mismatch(a1);
        for (int it = 0; it < 60; it++) {
            double mid = 0.5 * (a1 + b1), fm = mismatch(mid);
            if (fm * fa < 0) b1 = mid; else { a1 = mid; fa = fm; }
        }
        double E = 0.5 * (a1 + b1);
        std::printf("Z=%g  eps_finite=%.10f  eps_point=%.10f  diff=%.3e  (zeta=%.4e, rms=%.3e bohr)\n", Zc, E, Ept, E - Ept, zeta, std::sqrt(1.5 / zeta));
        if (std::getenv("TABLE")) print_table(E);
    }
}
