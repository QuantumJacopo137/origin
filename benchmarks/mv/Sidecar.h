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

// JSON sidecar of the saved wavefunctions: written by b_mv2_belike (SAVE_PACKED / SAVE_TREES), read by cov_maps and by the tests (tests/mv/mv_cov_pack.cpp).
#pragma once

#include "BenchCommon.h"
#include "StartGuess.h"

#include "mv/Covariants.h"
#include "mv/KramersGauge.h"
#include "utils/Printer.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace mrcpp {
namespace bench {

// ---------------------------------------------------------------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------------------------------------------------------------
struct SaveInfo {
    const System *sys;
    double prec, pack_prec, c, etot;
    int k, iters, nodes;
    std::string type, status;
    bool converged;
    std::vector<double> eps;
    std::vector<mv::GaugeInfo> gauge;
};
inline void write_list(std::FILE *f, const char *name, const std::vector<std::string> &v) {
    std::fprintf(f, "\"%s\": [", name);
    for (size_t j = 0; j < v.size(); j++) std::fprintf(f, "%s\"%s\"", j ? ", " : "", v[j].c_str());
    std::fprintf(f, "]");
}
inline void write_sidecar(const std::string &dir, const std::string &stem, const SaveInfo &I, const std::vector<std::string> &pack_files, const std::vector<std::string> &spinor_files) {
    std::FILE *f = std::fopen((dir + "/" + stem + ".json").c_str(), "w");
    if (f == nullptr) MSG_ABORT("cannot write the wavefunction sidecar");
    const System &sys = *I.sys;
    std::fprintf(f, "{\n  \"system\": \"%s\", \"Z\": %g, \"zH\": %g, \"npairs\": %d, \"nelec\": %d,\n", sys.name.c_str(), sys.Z, sys.zH, sys.N, sys.nelec());
    std::fprintf(f, "  \"prec\": %g, \"k\": %d, \"box_scale\": -4, \"box_corner\": [-1,-1,-1], \"box_n\": [2,2,2], \"max_depth\": 25, \"basis\": \"interpolating\",\n", I.prec, I.k);
    std::fprintf(f, "  \"packing\": \"%s\", \"c\": %.12g, \"iters\": %d, \"nodes\": %d, \"etot\": %.12f, \"eps\": [", I.type.c_str(), I.c, I.iters, I.nodes, I.etot);
    for (size_t j = 0; j < I.eps.size(); j++) std::fprintf(f, "%s%.12f", j ? ", " : "", I.eps[j]);
    std::fprintf(f, "],\n  \"converged\": %s, \"status\": \"%s\", \"git_hash\": \"%s\", \"build_id\": \"%s\",\n", I.converged ? "true" : "false", I.status.c_str(), BENCH_GIT_HASH, BENCH_BUILD_ID);
    std::fprintf(f, "  \"content\": \"%s\", \"pack_convention\": \"G\", \"sigma_beta\": %d, \"pack_prec\": %g, \"partner_rule\": \"Pi_T = 2 Pi0 - Pi\",\n", pack_files.empty() ? "spinor" : "covariant_pack_v1", static_cast<int>(mv::sigma_beta), I.pack_prec);
    std::fprintf(f, "  \"gauge\": {");
    const char *names[3] = {"jz_before", "jz_after", "offdiag"};
    for (int q = 0; q < 3; q++) {
        std::fprintf(f, "%s\"%s\": [", q ? ", " : "", names[q]);
        for (size_t a = 0; a < I.gauge.size(); a++) std::fprintf(f, "%s%.12f", a ? ", " : "", q == 0 ? I.gauge[a].jz_before : q == 1 ? I.gauge[a].jz_after : I.gauge[a].offdiag);
        std::fprintf(f, "]");
    }
    std::fprintf(f, "},\n  ");
    write_list(f, "files_pack", pack_files);
    std::fprintf(f, ", ");
    write_list(f, "files_spinor", spinor_files);
    std::fprintf(f, ", ");
    write_list(f, "files", pack_files.empty() ? spinor_files : pack_files); // "files" is what cov_maps reads: the trees of this sidecar
    std::fprintf(f, "\n}\n");
    std::fclose(f);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Reader
// Sidecar reader: a flat JSON object, read with a minimal scanner
// ---------------------------------------------------------------------------------------------------------------------------------
struct Sidecar {
    std::string path, dir, stem, system, packing, content{"spinor"}, convention;
    double Z{0}, zH{0}, prec{0}, c{0}, etot{0};
    int sigma_beta{0};
    bool converged{false};
    int k{0}, npairs{0};
    std::vector<std::string> files;
};

inline std::string slurp(const std::string &p) {
    std::ifstream f(p);
    if (not f) MSG_ABORT("cannot open " << p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
inline size_t key_pos(const std::string &t, const std::string &key) {
    const size_t p = t.find("\"" + key + "\"");
    if (p == std::string::npos) MSG_ABORT("sidecar has no field " << key);
    const size_t q = t.find(':', p);
    return q + 1;
}
inline double get_num(const std::string &t, const std::string &key) { return std::atof(t.c_str() + key_pos(t, key)); }
inline std::string get_str(const std::string &t, const std::string &key) {
    size_t p = t.find('"', key_pos(t, key));
    const size_t q = t.find('"', p + 1);
    return t.substr(p + 1, q - p - 1);
}
inline std::vector<std::string> get_strs(const std::string &t, const std::string &key) {
    std::vector<std::string> out;
    size_t p = key_pos(t, key);
    const size_t end = t.find(']', p);
    while (true) {
        p = t.find('"', p);
        if (p == std::string::npos or p > end) break;
        const size_t q = t.find('"', p + 1);
        out.push_back(t.substr(p + 1, q - p - 1));
        p = q + 1;
    }
    return out;
}
inline bool has_key(const std::string &t, const std::string &key) { return t.find("\"" + key + "\"") != std::string::npos; }
inline Sidecar read_sidecar(const std::string &path, bool force) {
    const std::string t = slurp(path);
    Sidecar s;
    s.path = path;
    const size_t sl = path.rfind('/');
    s.dir = (sl == std::string::npos) ? "." : path.substr(0, sl);
    s.stem = path.substr(sl == std::string::npos ? 0 : sl + 1);
    s.stem = s.stem.substr(0, s.stem.rfind(".json"));
    s.system = get_str(t, "system");
    s.packing = get_str(t, "packing");
    s.Z = get_num(t, "Z");
    s.zH = get_num(t, "zH");
    s.prec = get_num(t, "prec");
    s.c = get_num(t, "c");
    s.etot = get_num(t, "etot");
    s.k = static_cast<int>(get_num(t, "k"));
    s.npairs = static_cast<int>(get_num(t, "npairs"));
    s.files = get_strs(t, "files");
    if (has_key(t, "content")) s.content = get_str(t, "content");
    if (has_key(t, "pack_convention")) s.convention = get_str(t, "pack_convention");
    if (has_key(t, "sigma_beta")) s.sigma_beta = static_cast<int>(get_num(t, "sigma_beta"));
    s.converged = has_key(t, "converged") and t.compare(key_pos(t, "converged") + 1, 4, "true") == 0;
    if (not s.converged and not force) MSG_ABORT("sidecar " << path << ": the run did not converge (or the sidecar has no status); use --force 1 to read it anyway");
    if (s.content == "covariant_pack_v1" and (s.convention != "G" or s.sigma_beta != static_cast<int>(mv::sigma_beta))) MSG_ABORT("sidecar " << path << ": pack convention " << s.convention << " / sigma_beta " << s.sigma_beta << " is not the one compiled into cov_maps (G, " << static_cast<int>(mv::sigma_beta) << ")");
    // the MRA of the saved trees must be the one built in main()
    if (static_cast<int>(get_num(t, "box_scale")) != -4 or static_cast<int>(get_num(t, "max_depth")) != 25 or get_str(t, "basis") != "interpolating") MSG_ABORT("sidecar MRA (box, depth, basis) does not match the MRA of cov_maps");
    if (static_cast<int>(s.files.size()) != s.npairs) MSG_ABORT("sidecar: number of files differs from npairs");
    return s;
}


} // namespace bench
} // namespace mrcpp
