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

// E123 probe (referee measurements E1 and E3): per-iteration node counts of the component trees and the split of the Poisson stage into
// formation of the (pair-)densities and the Poisson solve. OFF unless the environment variable E123_TRACE=<csv file> is set; it only reads
// tree sizes and clocks, so it cannot change a number. Output: long-format CSV, one row per measured quantity and iteration:
//   run_key,iter,quantity,index,value
// Quantities (index in brackets): orb_nodes[orbital*10+component] nodes of each orbital tree, orb_norm2[same] its squared norm,
//   dens_nodes[orbital] direct density, pd_nodes[pair or component] pair/transition-density tree(s), pot_nodes[...] Poisson output tree(s),
//   t_form_s / t_solve_s [0] seconds spent forming densities / in apply(Poisson) during this iteration (summed over threads of the caller: wall time).
// Not part of src/. Include after BenchCommon.h.
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

namespace mrcpp {
namespace e123 {

inline const char *path() {
    static const char *p = std::getenv("E123_TRACE");
    return (p != nullptr and *p != '\0') ? p : nullptr;
}
inline bool on() { return path() != nullptr; }

struct Row {
    std::string q;
    int idx;
    double v;
};
inline std::vector<Row> &pending() {
    static std::vector<Row> r;
    return r;
}
inline std::map<std::string, double> &acc() {
    static std::map<std::string, double> m;
    return m;
}
/// Record a quantity for the current iteration
inline void note(const char *q, int idx, double v) {
    if (on()) pending().push_back({q, idx, v});
}
/// Scoped wall timer added into the accumulator `name` (a no-op when the probe is off)
struct Tm {
    const char *name;
    std::chrono::steady_clock::time_point t0;
    explicit Tm(const char *n)
            : name(n)
            , t0(on() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point()) {}
    ~Tm() {
        if (on()) acc()[name] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
};
/// Write and clear everything recorded since the last flush (call once per iteration, after the update)
inline void flush(int it) {
    if (not on()) return;
    const char *rk = std::getenv("RUN_KEY");
    const bool fresh = (std::FILE *)nullptr == std::fopen(path(), "r");
    std::FILE *f = std::fopen(path(), "a");
    if (f == nullptr) return;
    if (fresh) std::fprintf(f, "run_key,iter,quantity,index,value\n");
    for (const Row &r : pending()) std::fprintf(f, "%s,%d,%s,%d,%.10g\n", rk != nullptr ? rk : "", it, r.q.c_str(), r.idx, r.v);
    for (auto &kv : acc()) std::fprintf(f, "%s,%d,%s,0,%.6f\n", rk != nullptr ? rk : "", it, kv.first.c_str(), kv.second);
    std::fflush(f);
    std::fclose(f);
    pending().clear();
    acc().clear();
}

} // namespace e123
} // namespace mrcpp
