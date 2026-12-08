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

#pragma once

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/resource.h>

namespace mrcpp {
namespace bench {

/** @brief Analytic Dirac energy of a hydrogen-like ion with a point nucleus, rest energy included.
 *
 * @details For the 1s1/2 state: E = c^2 sqrt(1 - (Z/c)^2).
 * Subtract c^2 for the shifted energy used in the iteration (epsilon = E - M with M = c^2).
 * Only n = 1, kappa = -1 is implemented here (Phase 0 gate). Z = 80 needs the finite-nucleus
 * reference values instead (see GATL_plan.md, Phase 0).
 */
inline double dirac_1s_energy(double Z, double c = 137.035999084) {
    double a = Z / c;
    return c * c * std::sqrt(1.0 - a * a);
}

/// Analytic Dirac energy (rest energy included) of state (n, kappa) for a point nucleus
inline double dirac_energy(double Z, int n, int kappa, double c = 137.035999084) {
    double a = Z / c;
    double kap = std::abs(kappa);
    double d = (n - kap) + std::sqrt(kap * kap - a * a);
    return c * c / std::sqrt(1.0 + (a / d) * (a / d));
}

/// Shifted energy epsilon = E - c^2
inline double dirac_1s_shifted(double Z, double c = 137.035999084) { return dirac_1s_energy(Z, c) - c * c; }


// ---------------------------------------------------------------------------------------------------------------------------------
// Finite nucleus (Gaussian charge with the rms radius of a Fermi nucleus), and the CSV row every showcase driver appends.
// Half-density radii c (bohr) given by the project owner; skin t = 2.3 fm, a = t / (4 ln 3);  <r^2> = 3/5 c^2 + 7/5 pi^2 a^2;
// Gaussian rho(r) = Z (zeta/pi)^(3/2) exp(-zeta r^2) with <r^2> = 3/(2 zeta):  V(r) = -Z erf(sqrt(zeta) r) / r.
// ---------------------------------------------------------------------------------------------------------------------------------
inline double nuclear_half_radius(int Z) {
    switch (Z) {
        case 1: return 1.3223400000e-5;   // H
        case 2: return 2.6317156849e-5;   // He
        case 4: return 3.0335594105e-5;   // Be
        case 10: return 5.589069419823e-5; // Ne
        case 18: return 6.883945959801e-5; // Ar
        case 36: return 9.1668391309e-5;   // Kr
        case 54: return 1.0776168501e-4;   // Xe
        case 80: return 1.243324938394e-4; // Hg
        case 92: return 1.3202606322e-4;   // U
        case 94: return 1.3314484402e-4;   // Pu
        default: return -1.0;
    }
}
/// Gaussian exponent zeta for nuclear charge Z (0 if Z is not in the table: then the old smoothed Coulomb potential is used)
inline double nuclear_zeta(double Z) {
    double c = nuclear_half_radius(static_cast<int>(Z + 0.5));
    if (c < 0.0) return 0.0;
    const double fm = 1.8897261246e-5, a = 2.3 * fm / (4.0 * std::log(3.0));
    const double r2 = 0.6 * c * c + 1.4 * M_PI * M_PI * a * a;
    return 1.5 / r2;
}
/// Nuclear attraction at radius r. NUC=smooth in the environment selects the old smoothed Coulomb (HFYGB) for comparison.
inline double nuc_potential(double Z, double prec, double r) {
    static const double zeta = std::getenv("NUC") ? 0.0 : nuclear_zeta(Z);
    if (zeta > 0.0) {
        double sz = std::sqrt(zeta);
        return (r < 1e-12) ? -Z * 2.0 * sz / std::sqrt(M_PI) : -Z * std::erf(sz * r) / r;
    }
    const double sm = std::cbrt(0.00435 * prec / std::pow(Z, 5));
    double u = r / sm;
    double s = (u < 1e-8) ? 2.0 / std::sqrt(M_PI) : std::erf(u) / u;
    return -Z / sm * (s + (std::exp(-u * u) + 16.0 * std::exp(-4.0 * u * u)) / (3.0 * std::sqrt(M_PI)));
}

inline const std::chrono::steady_clock::time_point t_program_start = std::chrono::steady_clock::now();

/// Append one result row to $RESULT_CSV (if set): system, Z, layout, precision, order, iterations, energies, CPU, wall, peak memory, size.
inline void write_row(const char *system, const char *layout, double Z, double prec, int k, int iters, double eps, double etot, int nodes, long sizeKB, const char *status, const char *note = "") {
    const char *path = std::getenv("RESULT_CSV");
    if (not path) return;
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    double cpu = ru.ru_utime.tv_sec + 1e-6 * ru.ru_utime.tv_usec + ru.ru_stime.tv_sec + 1e-6 * ru.ru_stime.tv_usec;
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_program_start).count();
    bool fresh = (std::FILE *)nullptr == std::fopen(path, "r");
    std::FILE *f = std::fopen(path, "a");
    if (not f) return;
    if (fresh) std::fprintf(f, "system,Z,layout,prec,k,iters,eps,etot,cpu_s,cpu_per_iter,wall_s,rss_mb,nodes,sizeKB,status,note\n");
    std::fprintf(f, "%s,%g,%s,%g,%d,%d,%.10f,%.10f,%.2f,%.3f,%.2f,%.0f,%d,%ld,%s,%s\n", system, Z, layout, prec, k, iters, eps, etot, cpu, iters > 0 ? cpu / iters : 0.0, wall, ru.ru_maxrss / 1048576.0, nodes, sizeKB, status, note);
    std::fclose(f);
}

/** @brief Per-stage numbers for the Phase 0 profile table (go/no-go 1). */
struct StageStats {
    std::string name;
    double seconds{0.0};
    int nNodes{0};
    long long bytes{0};
};

/** @brief Operations both baselines (B0', B0-split) must offer. Tree type is hidden behind Spinor.
 *
 * @details Same first-order Dirac-Coulomb iteration of theory.md section 2 is run through this
 * interface for every representation. Methods are listed in HANDOVER.md Phase 0, task 1.
 */
template <class Spinor> struct SpinorOps {
    virtual ~SpinorOps() = default;
    virtual void project(double prec, Spinor &out) = 0;
    virtual void add(double prec, Spinor &out, const Spinor &a, const Spinor &b) = 0;
    virtual void scale_right_complex(double prec, Spinor &out, const Spinor &in, double a, double b) = 0;
    virtual void apply_helmholtz(double prec, Spinor &out, double mu, const Spinor &in) = 0;
    virtual void apply_poisson(double prec, Spinor &out, const Spinor &in) = 0;
    virtual void dirac_operator(double prec, Spinor &out, const Spinor &in) = 0;
    virtual void crop(double prec, Spinor &s) = 0;
    virtual double norm(const Spinor &s) const = 0;
    virtual int node_count(const Spinor &s) const = 0;
    virtual long long bytes(const Spinor &s) const = 0;
};

} // namespace bench
} // namespace mrcpp
