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

/** @file biquat.h
 *  @brief Point-level algebra of the biquaternion packing of the Dirac spinor: physical i = central pseudoscalar I.
 *
 * @details Reference: claude_docs/theory_biquaternion.md, claude_docs/biquaternion_plan.md.
 * A Dirac column psi = (a, b, d, f) is stored as the complex quaternion B = z0 + z_k e_k with M(B) = [[a, d], [b, f]], e_k -> -i sigma_k, I -> i:
 *   z0 = (a+f)/2, z1 = i(b+d)/2, z2 = (b-d)/2, z3 = i(a-f)/2,
 * multiplied by sqrt(2) in storage (orthonormal coefficients: sum of the eight squared channels = psi^dagger psi, so g(X,Y) = Re psi^dagger phi).
 * The channels of z = P + i Q are the same eight channels as in the Hestenes packing, X = P + I Q (hestenes::split / join), with I = g0123 central in Even13.
 * Operators (physical i = I B, alpha_k = s_k B s1, beta = B s3, s_k = I e_k = -g0k) are signed permutations from the blade tables.
 * T is the 4c operator diag(i sigma2, i sigma2) K (the Hestenes code's sign); every table is checked against explicit 4x4 matrices in tests/mv/mv_biquat_algebra.cpp.
 * This file only adds tables and point formulas; the generic tree code (KramersLinAlg.h, DensityCalculators.h, DiracCalculator.h) takes the packing as a template argument.
 */

#include "mv/Multivector.h"
#include "mv/algebra.h"
#include "mv/hestenes.h"

#include <array>
#include <complex>

namespace mrcpp {
namespace mv {
namespace biquat {

using BQ = Biquaternion;
using QT = Quaternion;
using Cx = std::complex<double>;
using Ham = std::array<double, 4>;

/// 1/sqrt(2): the storage of the coefficients is sqrt(2) z, so unpacking multiplies by 1/sqrt(2)
inline constexpr double inv_sqrt2 = 0.70710678118654752440;

// ---------------------------------------------------------------------------------------------------------------------------------
// Generators: i = I (central, left = right), beta[B] = B s3, alpha_k[B] = s_k B s1, T = (g0 B g013) [Hestenes sign]
// ---------------------------------------------------------------------------------------------------------------------------------
inline constexpr SignedPerm<8> i_perm = left_mult<Even13>(0b1111);
inline constexpr SignedPerm<8> beta_perm = right_mult<Even13>(0b1001, -1);
inline constexpr std::array<SignedPerm<8>, 3> alpha_perm = {sandwich<Even13>(0b0011, 0b0011), sandwich<Even13>(0b0101, 0b0011), sandwich<Even13>(0b1001, 0b0011)};
inline constexpr SignedPerm<8> T_perm = sandwich<Even13>(0b0001, 0b1011);
inline constexpr SignedPerm<8> id_perm = hestenes::id_perm;
/// T followed by i
inline constexpr SignedPerm<8> TJ_perm = compose(T_perm, i_perm);
/// coefficient conjugation B* = g0 B g0 (z_mu -> z_mu^*), equal to hestenes::beta_perm as a table
inline constexpr SignedPerm<8> conj_perm = sandwich<Even13>(0b0001, 0b0001);

// ---------------------------------------------------------------------------------------------------------------------------------
// Packing of a Dirac column (sqrt(2) storage) and the split into the two quaternions (P, Q): B = P + I Q with z = P + i Q
// ---------------------------------------------------------------------------------------------------------------------------------
inline BQ pack(const std::array<Cx, 4> &psi) {
    const Cx a = psi[0], b = psi[1], d = psi[2], f = psi[3];
    const Cx i1(0.0, 1.0);
    const Cx z[4] = {(a + f) * inv_sqrt2, i1 * (b + d) * inv_sqrt2, (b - d) * inv_sqrt2, i1 * (a - f) * inv_sqrt2};
    return hestenes::join({z[0].real(), z[1].real(), z[2].real(), z[3].real()}, {z[0].imag(), z[1].imag(), z[2].imag(), z[3].imag()});
}
inline std::array<Cx, 4> unpack(const BQ &X) {
    const hestenes::PQ s = hestenes::split(X);
    const Cx z0(s.P[0], s.Q[0]), z1(s.P[1], s.Q[1]), z2(s.P[2], s.Q[2]), z3(s.P[3], s.Q[3]);
    const Cx mi(0.0, -1.0);
    return {(z0 + mi * z3) * inv_sqrt2, (mi * z1 + z2) * inv_sqrt2, (mi * z1 - z2) * inv_sqrt2, (z0 - mi * z3) * inv_sqrt2};
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Real inner product g (= hestenes::g, sum of the eight channel products), complex overlap h, Kramers pair density k, module product
// ---------------------------------------------------------------------------------------------------------------------------------
constexpr double g(const BQ &X, const BQ &Y) { return hestenes::g(X, Y); }
/// h(X, Y) = g(X, Y) + i g(I X, Y): linear in Y (i = I), antilinear in X; equals psi_X^dagger psi_Y for the sqrt(2) storage
constexpr Cx h(const BQ &X, const BQ &Y) { return Cx(hestenes::g(X, Y), hestenes::g(hestenes::apply_perm(i_perm, X), Y)); }

/// Pair density k(U, Y) = [h(U,Y)]_J - e2 [h(TU,Y)]_J as a Hamilton quaternion (Re z, Im w, -Re w, -Im z), stored with hestenes::to_storage
constexpr Ham pair_density_ham(const BQ &U, const BQ &Y) {
    const Cx z = h(U, Y), w = h(hestenes::apply_perm(T_perm, U), Y);
    return {z.real(), w.imag(), -w.real(), -z.imag()};
}
constexpr QT pair_density(const BQ &U, const BQ &Y) { return hestenes::to_storage(pair_density_ham(U, Y)); }
constexpr QT qconj(const QT &k) { return hestenes::qconj(k); }

/// U z + (T U) w with complex scalars acting through i = I (the 4c form that the module product must reproduce)
constexpr BQ complex_combination(const BQ &U, Cx z, const BQ &TU, Cx w) {
    BQ r = U * z.real() + hestenes::apply_perm(i_perm, U) * z.imag();
    r += TU * w.real() + hestenes::apply_perm(i_perm, TU) * w.imag();
    return r;
}

/// Module product U (x) k = U z + (T U) w with (z, w) decoded from the Hamilton form k = (Re z, Im w, -Re w, -Im z); conj_k: k -> conjugate (z -> z^*, w -> -w)
constexpr BQ module_product(const BQ &U, const QT &ks, bool conj_k = false) {
    Ham k = hestenes::from_storage(ks);
    if (conj_k) k = hestenes::qbar(k);
    return complex_combination(U, Cx(k[0], -k[3]), hestenes::apply_perm(T_perm, U), Cx(-k[2], k[1]));
}

/// Packing policy for the generic tree code (same interface as hestenes::HestenesPacking)
struct BiquatPacking {
    static constexpr const char *label = "1B";
    static constexpr SignedPerm<8> id_perm = biquat::id_perm;
    static constexpr SignedPerm<8> i_perm = biquat::i_perm;
    static constexpr SignedPerm<8> beta_perm = biquat::beta_perm;
    static constexpr std::array<SignedPerm<8>, 3> alpha_perm = biquat::alpha_perm;
    static constexpr SignedPerm<8> T_perm = biquat::T_perm;
    static constexpr SignedPerm<8> TJ_perm = biquat::TJ_perm;
    static BQ pack(const std::array<Cx, 4> &psi) { return biquat::pack(psi); }
    static std::array<Cx, 4> unpack(const BQ &X) { return biquat::unpack(X); }
    static constexpr Cx h(const BQ &X, const BQ &Y) { return biquat::h(X, Y); }
    static constexpr QT pair_density(const BQ &U, const BQ &Y) { return biquat::pair_density(U, Y); }
    static constexpr BQ module_product(const BQ &U, const QT &k, bool conj_k = false) { return biquat::module_product(U, k, conj_k); }
    static constexpr QT qconj(const QT &k) { return biquat::qconj(k); }
};

} // namespace biquat
} // namespace mv
} // namespace mrcpp
