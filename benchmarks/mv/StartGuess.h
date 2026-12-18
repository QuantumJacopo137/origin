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

// The systems of the paper, their common analytic start guess, and its embedding into the four stored representations (4c, 2q, 1B, 1H).
// One 4-spinor psi(r) = (L_up, L_down, S_up, S_down) in the Dirac representation is the single source of truth: every driver projects
// the embedding of the same psi. Benchmark code, not part of src/.
#pragma once

#include "BenchCommon.h"

#include "mv/Multivector.h"
#include "mv/biquat.h"
#include "mv/hestenes.h"
#include "trees/FunctionTree.h"
#include "utils/math_utils.h"

#include <array>
#include <cmath>
#include <functional>
#include <string>

namespace mrcpp {
namespace bench {

using Spinor4 = std::array<ComplexDouble, 4>;

/** @brief A system of the run matrix: N Kramers pairs (one representative each), electron-electron terms on or off, nuclei on the z axis.
 *
 * @details hlike (N = 1, one electron), helike (N = 1, two electrons), belike (N = 2), lih (Li at the origin, H at z = 3.015 bohr),
 * hgh (Hg 77+, four electrons, H at z = 3.337 bohr) and hgh1e (one-electron HgH 80+, open shell, no electron-electron terms).
 */
struct System {
    std::string name;
    int N{1};
    bool ee{false};
    double Z{1.0}; ///< nuclear charge of the atom or the heavy centre
    double zH{0.0}; ///< position of the hydrogen nucleus on the z axis (0: atom)
    bool molecule() const { return zH > 0.0; }
    int nelec() const { return ee ? 2 * N : 1; }
    double totalZ() const { return Z + (molecule() ? 1.0 : 0.0); }
    double charge() const { return totalZ() - nelec(); }
};

inline System make_system(const std::string &name, double Z) {
    System s;
    s.name = name;
    s.Z = Z;
    if (name == "hlike") { s.N = 1; s.ee = false; }
    else if (name == "helike") { s.N = 1; s.ee = true; }
    else if (name == "belike") { s.N = 2; s.ee = true; }
    else if (name == "lih") { s.N = 2; s.ee = true; s.Z = 3.0; s.zH = 3.015; }
    else if (name == "hgh") { s.N = 2; s.ee = true; s.zH = 3.337; }
    else if (name == "hgh1e") { s.N = 1; s.ee = false; s.zH = 3.337; }
    else MSG_ABORT("SYSTEM must be hlike, helike, belike, lih, hgh or hgh1e");
    return s;
}

/// SYSTEM from the environment (default hlike)
inline System system_from_env(double Z) {
    const char *e = std::getenv("SYSTEM");
    return make_system(e != nullptr and std::string(e) != "" ? e : "hlike", Z);
}

inline double r_heavy(const Coord<3> &r) { return std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]); }
inline double r_hydrogen(const System &s, const Coord<3> &r) { return std::sqrt(r[0] * r[0] + r[1] * r[1] + (r[2] - s.zH) * (r[2] - s.zH)); }

/// Nuclear attraction of the system (Gaussian nuclei, one model for all drivers)
inline double nuclear_attraction(const System &s, const Coord<3> &r) {
    if (not s.molecule()) return nucg(s.Z, r_heavy(r));
    return nucg(s.Z, r_heavy(r)) + nucg(1.0, r_hydrogen(s, r));
}

/// Normalised hydrogenic 1s and 2s shapes with exponent zeta: sqrt(zeta^3/pi) e^{-zeta r} and sqrt(zeta^3/pi) (1 - zeta r) e^{-zeta r}
inline double shape_1s(double zeta, double r) { return std::sqrt(zeta * zeta * zeta / M_PI) * std::exp(-zeta * r); }
inline double shape_2s(double zeta, double r) { return std::sqrt(zeta * zeta * zeta / M_PI) * (1.0 - zeta * r) * std::exp(-zeta * r); }

/** @brief The analytic start guess of orbital a (Kramers representative a): large component, spin up, small component zero.
 *
 * @details hlike Z: 1s(Z).  helike: 1s(Z - 0.3).  belike: 1s(Z - 0.3) and 2s((Z - 2.05)/2).
 * lih: sigma1 = 1s(2.7) on Li, sigma2 = 1s(0.7) on Li + 0.5 1s(1) on H.
 * hgh: sigma1 = 1s(Z - 0.3) on Hg, sigma2 = 2s((Z - 2.05)/2) on Hg + 0.3 1s(1) on H.  hgh1e: 1s(Z) on Hg + 0.05 1s(1) on H.
 * The common Loewdin step normalises and orthogonalises the set, so only the shapes matter here.
 */
inline Spinor4 start_guess(const System &s, int a, const Coord<3> &r) {
    const double rh = r_heavy(r);
    double phi = 0.0;
    if (s.name == "hlike") phi = shape_1s(s.Z, rh);
    else if (s.name == "helike") phi = shape_1s(s.Z - 0.3, rh);
    else if (s.name == "belike") phi = (a == 0) ? shape_1s(s.Z - 0.3, rh) : shape_2s((s.Z - 2.05) / 2.0, rh);
    else if (s.name == "lih") phi = (a == 0) ? shape_1s(2.7, rh) : shape_1s(0.7, rh) + 0.5 * shape_1s(1.0, r_hydrogen(s, r));
    else if (s.name == "hgh") phi = (a == 0) ? shape_1s(s.Z - 0.3, rh) : shape_2s((s.Z - 2.05) / 2.0, rh) + 0.3 * shape_1s(1.0, r_hydrogen(s, r));
    else phi = shape_1s(s.Z, rh) + 0.05 * shape_1s(1.0, r_hydrogen(s, r)); // hgh1e
    return {ComplexDouble(phi, 0.0), ComplexDouble(0.0, 0.0), ComplexDouble(0.0, 0.0), ComplexDouble(0.0, 0.0)};
}

/// First estimate of the (shifted) orbital energy of orbital a, only used before the first Fock matrix exists
inline double start_energy(const System &s, int a) {
    if (s.name == "lih") return a == 0 ? -4.5 : -0.3;
    const double n = (s.name == "belike" or s.name == "hgh") ? (a + 1.0) : 1.0;
    return -0.5 * s.Z * s.Z / (n * n);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Embeddings of one 4-spinor into the stored representations. Every sign comes from src/mv (hestenes.h, biquat.h), none is typed here.
//   4c  : four complex components, as given
//   2q  : the module form (q_L, q_S) = (P, Q e3) of the Hestenes packing, each stored as a Quaternion (Even30) coefficient
//   1H  : mv::hestenes::HestenesPacking::pack     1B : mv::biquat::BiquatPacking::pack
// unembed_* are the inverse maps, used by the embedding test and by the covariant tools to read a stored spinor as a Dirac column.
// ---------------------------------------------------------------------------------------------------------------------------------
struct QQ {
    mv::Quaternion L, S;
};

inline QQ embed_2q(const Spinor4 &psi) {
    namespace hs = mv::hestenes;
    const std::array<hs::Ham, 2> m = hs::module_of(hs::pack(psi));
    return {hs::to_storage(m[0]), hs::to_storage(m[1])};
}
inline Spinor4 unembed_2q(const QQ &q) {
    namespace hs = mv::hestenes;
    const hs::Ham P = hs::from_storage(q.L);
    const hs::Ham S = hs::from_storage(q.S);
    const hs::Ham Qh = hs::qscale(hs::qmul(S, hs::q_e3), -1.0); // S = Q e3, e3^{-1} = -e3
    return hs::unpack(hs::join(P, Qh));
}

template <class Pk> inline mv::Biquaternion embed_biquaternion(const Spinor4 &psi) { return Pk::pack(psi); }
template <class Pk> inline Spinor4 unembed_biquaternion(const mv::Biquaternion &X) { return Pk::unpack(X); }

/// Kramers partner of a Dirac column (-phi1*, phi0*, -phi3*, phi2*)
inline Spinor4 kramers_partner(const Spinor4 &p) { return {-std::conj(p[1]), std::conj(p[0]), -std::conj(p[3]), std::conj(p[2])}; }

/// Row of the legacy four-tree 4c drivers (b0_*.cpp, type "4T-4c") in the v3 CSV. They keep their own start guess, Gram-Schmidt step and
/// energy-only stopping rule: the row says so in `start_guess` and `note`; they serve as the internal cross-check, not as the baseline.
inline void write_row_4t(const char *system, const char *driver, double Z, double prec, int k, int iters, double eps1, double etot, long nodes, long sizeKB, const char *status, const char *note) {
    const System sys = make_system(system, Z);
    RunRecord r;
    r.system = sys.name;
    r.charge = sys.charge();
    r.Z = sys.Z;
    r.type = "4T-4c";
    r.driver = driver;
    r.prec = prec;
    r.k = k;
    r.iters = iters;
    r.npairs = sys.N;
    r.eps1 = eps1;
    r.etot = etot;
    r.stored_kb = sizeKB;
    r.nodes = nodes;
    r.status = status;
    r.note = std::string(note) + (std::string(note).empty() ? "" : ";") + "legacy_recipe";
    r.start_guess = "legacy";
    r.ratio_ok = 0;
    write_row_v3(r);
}

} // namespace bench
} // namespace mrcpp
