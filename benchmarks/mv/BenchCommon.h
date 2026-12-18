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

// Shared pieces of the v3 benchmark drivers (b4c_cf, b_qq_gen, b_mv2_belike): one nuclear model, one convergence test, one per-iteration log
// line, memory counters and the v3 CSV row. Benchmark code, not part of src/.
#pragma once

#include "SpinorOps.h"

#include "utils/Printer.h"
#include "utils/omp_utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>
#include <vector>

#include <sys/resource.h>
#include <unistd.h>

#ifdef __APPLE__
#include <mach/mach.h>
#endif

#ifndef BENCH_GIT_HASH
#define BENCH_GIT_HASH "unknown"
#endif
#ifndef BENCH_BUILD_ID
#define BENCH_BUILD_ID "unknown"
#endif

namespace mrcpp {
namespace bench {

/// Speed of light in atomic units; the CLIGHT environment variable overrides it (used only by the larger-c covariant runs)
inline double light_speed() {
    const char *s = std::getenv("CLIGHT");
    if (s == nullptr or std::string(s).empty()) return 137.035999084;
    const double c = std::atof(s);
    if (not(c > 1.0)) MSG_ABORT("CLIGHT must be a number larger than 1");
    return c;
}

/// Line-buffered stdout and stderr: a killed run keeps every line written so far (call first in main)
inline void init_logging() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::setvbuf(stderr, nullptr, _IOLBF, 0);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// One nuclear model for every driver: Gaussian charge with the rms radius of the table in SpinorOps.h (nuclear_zeta). Li (Z = 3) is not in
// that table: its rms radius is the Li-7 value 2.444 fm (assumed, as in the earlier LiH drivers).
// ---------------------------------------------------------------------------------------------------------------------------------
inline double nuclear_zeta_any(double Z) {
    if (Z > 2.5 and Z < 3.5) {
        const double rms = 2.444 * 1.8897261246e-5;
        return 1.5 / (rms * rms);
    }
    const double zeta = nuclear_zeta(Z);
    if (zeta <= 0.0) MSG_ABORT("No nuclear radius in the table for this Z");
    return zeta;
}
/// Attraction -Z erf(sqrt(zeta) r) / r of a Gaussian nucleus (finite at r = 0)
inline double nucg(double Z, double r) {
    const double sz = std::sqrt(nuclear_zeta_any(Z));
    return (r < 1e-12) ? -Z * 2.0 * sz / std::sqrt(M_PI) : -Z * std::erf(sz * r) / r;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Memory and time
// ---------------------------------------------------------------------------------------------------------------------------------
inline double rss_now_mb() {
#ifdef __APPLE__
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) return info.resident_size / 1048576.0;
    return 0.0;
#else
    long pages = 0, resident = 0;
    std::FILE *f = std::fopen("/proc/self/statm", "r");
    if (f == nullptr) return 0.0;
    if (std::fscanf(f, "%ld %ld", &pages, &resident) != 2) resident = 0;
    std::fclose(f);
    return resident * static_cast<double>(sysconf(_SC_PAGESIZE)) / 1048576.0;
#endif
}
inline double rss_peak_mb() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return ru.ru_maxrss / 1048576.0; // bytes
#else
    return ru.ru_maxrss / 1024.0; // kB
#endif
}
inline double cpu_seconds() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_utime.tv_sec + 1e-6 * ru.ru_utime.tv_usec + ru.ru_stime.tv_sec + 1e-6 * ru.ru_stime.tv_usec;
}
inline double wall_seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_program_start).count(); }

// ---------------------------------------------------------------------------------------------------------------------------------
// Convergence test, the same for every type: after at least 3 iterations, for 2 iterations in a row
//   (a) every orbital energy (and the total energy of a many-electron system) changes by less than 0.01 prec (relative),
//   (b) the orbital update norm is below 10 prec.
// The update norm is the occupied-subspace residual max_i sqrt(1 - sum_j |<x_j|new_i>|^2) over the old normalised representatives and
// their Kramers partners x_j: unlike ||new - old|| it does not depend on the phase or on the choice of the Kramers representative.
// ---------------------------------------------------------------------------------------------------------------------------------
class Convergence {
public:
    explicit Convergence(double prec, int minIter = 3, int needed = 2)
            : prec(prec)
            , minIter(minIter)
            , needed(needed) {}
    /// Returns true when converged. etot is ignored if useEtot is false (one-electron systems)
    bool update(int it, const std::vector<double> &eps, double etot, bool useEtot, double updateNorm) {
        bool small = have_old and updateNorm < 10.0 * prec;
        if (have_old) {
            for (size_t j = 0; j < eps.size(); j++) small = small and std::abs(eps[j] - eps_old[j]) < 0.01 * prec * std::abs(eps[j]);
            if (useEtot) small = small and std::abs(etot - etot_old) < 0.01 * prec * std::abs(etot);
        }
        eps_old = eps;
        etot_old = etot;
        have_old = true;
        last_update = updateNorm;
        count = small ? count + 1 : 0;
        return count >= needed and it >= minIter;
    }
    double lastUpdate() const { return last_update; }

private:
    double prec;
    int minIter, needed;
    int count{0};
    bool have_old{false};
    std::vector<double> eps_old;
    double etot_old{0.0};
    double last_update{0.0};
};

/// One log line per iteration, the same in every driver
inline void iter_log(int it, const std::vector<double> &eps, double etot, double dE, double updateNorm, long nodes) {
    std::printf("ITER %d eps", it);
    for (double e : eps) std::printf(" %.10f", e);
    std::printf(" etot %.10f dE %.3e update %.3e nodes %ld rss_now_mb %.0f rss_peak_mb %.0f wall_s %.2f\n", etot, dE, updateNorm, nodes, rss_now_mb(), rss_peak_mb(), wall_seconds());
    std::fflush(stdout);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// v3 result row (appended to $RESULT_CSV; also fsync-ed, so a killed run keeps it)
// ---------------------------------------------------------------------------------------------------------------------------------
struct RunRecord {
    std::string system, type, driver, status{"fail"}, note, start_guess{"v3"};
    double charge{0.0}, Z{0.0}, prec{0.0};
    int k{7}, iters{0}, npairs{1};
    double eps1{0.0}, eps2{0.0}, etot{0.0};
    double setup_wall_s{0.0}, rss_base_mb{0.0}, max_update_norm{0.0};
    long stored_kb{0}, nodes{0};
    int ratio_ok{1}; ///< 0 for the legacy four-tree rows: never used in time, iteration or memory ratios (energy cross-check only)
};

/// Wall time at the end of the set-up (MRA, potential, first operators, start guess): the base for rss_net and setup_wall_s
inline double g_setup_wall = 0.0;
inline double g_rss_base = 0.0;
inline void mark_setup_done() {
    g_setup_wall = wall_seconds();
    g_rss_base = rss_now_mb();
}

inline int env_repeat() { return std::getenv("REPEAT") ? std::atoi(std::getenv("REPEAT")) : 1; }

inline const char *csv_header() {
    return "system,charge,Z,type,driver,prec,k,repeat,iters,eps_1,eps_2,etot,wall_s,cpu_s,wall_per_iter,cpu_per_iter,setup_wall_s,rss_peak_mb,rss_base_mb,rss_net_mb,stored_kb,stored_kb_per_pair,nodes,max_update_norm,status,note,git_hash,build_id,omp_threads,start_guess,c_light,date,ratio_ok";
}

inline void write_row_v3(const RunRecord &r) {
    const char *path = std::getenv("RESULT_CSV");
    if (path == nullptr) return;
    const double wall = wall_seconds(), cpu = cpu_seconds(), peak = rss_peak_mb();
    char date[32];
    const std::time_t now = std::time(nullptr);
    std::strftime(date, sizeof(date), "%Y-%m-%dT%H:%M:%S", std::localtime(&now));
    const bool fresh = (std::FILE *)nullptr == std::fopen(path, "r");
    std::FILE *f = std::fopen(path, "a");
    if (f == nullptr) return;
    if (fresh) std::fprintf(f, "%s\n", csv_header());
    const double its = r.iters > 0 ? r.iters : 1;
    std::fprintf(f, "%s,%g,%g,%s,%s,%g,%d,%d,%d,%.12f,%.12f,%.12f,%.2f,%.2f,%.3f,%.3f,%.2f,%.0f,%.0f,%.0f,%ld,%ld,%ld,%.3e,%s,%s,%s,%s,%d,%s,%.9f,%s,%d\n", r.system.c_str(), r.charge, r.Z, r.type.c_str(), r.driver.c_str(), r.prec, r.k, env_repeat(), r.iters, r.eps1, r.eps2, r.etot, wall, cpu, wall / its, cpu / its, g_setup_wall, peak,
                 g_rss_base, peak - g_rss_base, r.stored_kb, r.stored_kb / std::max(1, r.npairs), r.nodes, r.max_update_norm, r.status.c_str(), r.note.c_str(), BENCH_GIT_HASH, BENCH_BUILD_ID, mrcpp_get_max_threads(), r.start_guess.c_str(), light_speed(), date, r.ratio_ok);
    std::fflush(f);
    fsync(fileno(f));
    std::fclose(f);
}

} // namespace bench
} // namespace mrcpp
