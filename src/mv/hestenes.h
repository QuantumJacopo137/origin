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

/** @file hestenes.h
 *  @brief Point-level algebra of the Dirac-Hestenes (1bq) spinor: generators, packing, overlap, Kramers pair density, module product.
 *
 * @details Reference: see the theory section of the paper (code convention X = X_H^* = g0 X_H g0).
 * Everything that depends on how the four complex components are stored in the 8 channels is collected in this file:
 *   - the generators i, beta, alpha_k, T as signed permutations (`i_perm`, `beta_perm`, `alpha_perm`, `T_perm`),
 *   - the packing (`pack`, `unpack`) and the split of a spinor into the two quaternions (P, Q) (`split`, `join`),
 *   - the Hamilton <-> Even30 storage map of quaternion trees (`to_storage`, `from_storage`).
 * A different packing (for instance the Weyl/chiral one) swaps these tables and the split, and reuses the rest.
 * No sign in this file is typed in by hand except the packing formulas of theory_hestenes.md section 2; products come from the blade tables.
 */

#include "mv/Multivector.h"
#include "mv/algebra.h"

#include <array>
#include <complex>

namespace mrcpp {
namespace mv {
namespace hestenes {

using BQ = Biquaternion;
using QT = Quaternion;
using Cx = std::complex<double>;
using Ham = std::array<double, 4>; // Hamilton quaternion (q0, q1, q2, q3), e1 e2 = e3

// ---------------------------------------------------------------------------------------------------------------------------------
// Generators (code convention): i = right multiplication by J = g2 g1, beta = X*, alpha_k = left multiplication by g0 gk, T = -X* e2.
// ---------------------------------------------------------------------------------------------------------------------------------
inline constexpr SignedPerm<8> i_perm = right_mult<Even13>(0b0110, -1);
inline constexpr SignedPerm<8> beta_perm = sandwich<Even13>(0b0001, 0b0001);
inline constexpr std::array<SignedPerm<8>, 3> alpha_perm = {left_mult<Even13>(0b0011), left_mult<Even13>(0b0101), left_mult<Even13>(0b1001)};
inline constexpr SignedPerm<8> T_perm = sandwich<Even13>(0b0001, 0b1011);
inline constexpr SignedPerm<8> id_perm = [] {
    SignedPerm<8> p;
    for (int i = 0; i < 8; i++) { p.idx[i] = i; p.sign[i] = 1; }
    return p;
}();
/// T followed by J: the map X -> (T X) J that appears in (T U)[d]_J
inline constexpr SignedPerm<8> TJ_perm = compose(T_perm, i_perm);

// ---------------------------------------------------------------------------------------------------------------------------------
// Hamilton quaternions
// ---------------------------------------------------------------------------------------------------------------------------------
constexpr Ham qmul(const Ham &a, const Ham &b) {
    return {a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
}
constexpr Ham qbar(const Ham &a) { return {a[0], -a[1], -a[2], -a[3]}; }
constexpr Ham qadd(const Ham &a, const Ham &b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]}; }
constexpr Ham qscale(const Ham &a, double s) { return {s * a[0], s * a[1], s * a[2], s * a[3]}; }
inline constexpr Ham q_e2 = {0.0, 0.0, 1.0, 0.0};
inline constexpr Ham q_e3 = {0.0, 0.0, 0.0, 1.0};
/// [z]_J = Re z + Im z J, with J = -e3 (theory_hestenes.md section 1)
constexpr Ham embed_J(Cx z) { return {z.real(), 0.0, 0.0, -z.imag()}; }

// ---------------------------------------------------------------------------------------------------------------------------------
// Spinor <-> (P, Q).  Channels of Even13 = (P0, -Q1, -Q2, -Q3, P3, -P2, P1, Q0)  (theory_hestenes.md section 2, "Bridge")
// ---------------------------------------------------------------------------------------------------------------------------------
struct PQ {
    Ham P, Q;
};
constexpr PQ split(const BQ &X) { return {{X[0], X[6], -X[5], X[4]}, {X[7], -X[1], -X[2], -X[3]}}; }
constexpr BQ join(const Ham &P, const Ham &Q) {
    BQ X;
    X[0] = P[0]; X[1] = -Q[1]; X[2] = -Q[2]; X[3] = -Q[3];
    X[4] = P[3]; X[5] = -P[2]; X[6] = P[1]; X[7] = Q[0];
    return X;
}

/// Standard Dirac column psi = (a, b, d, f) -> X (theory_hestenes.md section 2): P = (a0, -b1, b0, -a1), Q = (-d1, -f0, -f1, -d0)
inline BQ pack(const std::array<Cx, 4> &psi) {
    const Cx a = psi[0], b = psi[1], d = psi[2], f = psi[3];
    return join({a.real(), -b.imag(), b.real(), -a.imag()}, {-d.imag(), -f.real(), -f.imag(), -d.real()});
}
inline std::array<Cx, 4> unpack(const BQ &X) {
    const PQ s = split(X);
    return {Cx(s.P[0], -s.P[3]), Cx(s.P[2], -s.P[1]), Cx(-s.Q[3], -s.Q[0]), Cx(-s.Q[1], -s.Q[2])};
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Real inner product g, complex overlap h, Kramers pair density k, module product
// ---------------------------------------------------------------------------------------------------------------------------------
constexpr double g(const BQ &X, const BQ &Y) {
    double s = 0.0;
    for (int i = 0; i < 8; i++) s += X[i] * Y[i];
    return s;
}
constexpr BQ apply_perm(const SignedPerm<8> &P, const BQ &X) {
    BQ r;
    for (int i = 0; i < 8; i++) r[P.idx[i]] += P.sign[i] * X[i];
    return r;
}
/// h(X, Y) = g(X, Y) + i g(X J, Y): linear in Y (right action of complex scalars), antilinear in X
constexpr Cx h(const BQ &X, const BQ &Y) { return Cx(g(X, Y), g(apply_perm(i_perm, X), Y)); }

/// Hamilton <-> storage in a FunctionTree<3, Quaternion> (Even30 blades 1, e12, e13, e23; Cl(1,3) g_jk -> -e_jk): (q0,q1,q2,q3) -> (q0,-q3,q2,-q1)
constexpr QT to_storage(const Ham &q) {
    QT r;
    r[0] = q[0]; r[1] = -q[3]; r[2] = q[2]; r[3] = -q[1];
    return r;
}
constexpr Ham from_storage(const QT &s) { return {s[0], -s[3], s[2], -s[1]}; }

/// Module form u = (P, Q e3) of a spinor: (q_L, q_S)
constexpr std::array<Ham, 2> module_of(const BQ &X) {
    const PQ s = split(X);
    return {s.P, qmul(s.Q, q_e3)};
}

/// Pair density k(U, Y) = u_L^bar y_L + u_S^bar y_S = [h(U,Y)]_J - e2 [h(TU,Y)]_J, as a Hamilton quaternion (32 multiplications)
constexpr Ham pair_density_ham(const BQ &U, const BQ &Y) {
    const auto u = module_of(U), y = module_of(Y);
    return qadd(qmul(qbar(u[0]), y[0]), qmul(qbar(u[1]), y[1]));
}
constexpr QT pair_density(const BQ &U, const BQ &Y) { return to_storage(pair_density_ham(U, Y)); }
constexpr QT qconj(const QT &k) { return to_storage(qbar(from_storage(k))); }

/// Module product U (x) k = (u_L k, u_S k) back in storage: P' = P k, Q' = -(Q e3 k) e3   (theory_hestenes.md fact 6). If conj_k, k is replaced by its conjugate.
constexpr BQ module_product(const BQ &U, const QT &ks, bool conj_k = false) {
    Ham k = from_storage(ks);
    if (conj_k) k = qbar(k);
    const auto u = module_of(U);
    const Ham P = qmul(u[0], k);
    const Ham S = qmul(u[1], k);
    return join(P, qscale(qmul(S, q_e3), -1.0));
}

/// Directly: U [z]_J + (T U) [w]_J, the 4c form that the module product must reproduce for k = [z]_J - e2 [w]_J
constexpr BQ complex_combination(const BQ &U, Cx z, const BQ &TU, Cx w) {
    BQ r = U * z.real() + apply_perm(i_perm, U) * z.imag();
    r += TU * w.real() + apply_perm(i_perm, TU) * w.imag();
    return r;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Packing policy (compile-time): everything the generic tree code (KramersLinAlg.h, DensityCalculators.h, DiracCalculator.h) needs to know
// about how a Dirac column is stored in the eight channels. This struct only refers to the tables above; the generic code with this policy
// (the default template argument everywhere) performs exactly the same operations as before the policy existed. The biquaternion policy is
// biquat::BiquatPacking (biquat.h). Interface: label, id/i/beta/alpha_k/T/TJ tables, pack, unpack, h, pair_density, module_product, qconj.
// ---------------------------------------------------------------------------------------------------------------------------------
struct HestenesPacking {
    static constexpr const char *label = "1H";
    static constexpr SignedPerm<8> id_perm = hestenes::id_perm;
    static constexpr SignedPerm<8> i_perm = hestenes::i_perm;
    static constexpr SignedPerm<8> beta_perm = hestenes::beta_perm;
    static constexpr std::array<SignedPerm<8>, 3> alpha_perm = hestenes::alpha_perm;
    static constexpr SignedPerm<8> T_perm = hestenes::T_perm;
    static constexpr SignedPerm<8> TJ_perm = hestenes::TJ_perm;
    static BQ pack(const std::array<Cx, 4> &psi) { return hestenes::pack(psi); }
    static std::array<Cx, 4> unpack(const BQ &X) { return hestenes::unpack(X); }
    static constexpr Cx h(const BQ &X, const BQ &Y) { return hestenes::h(X, Y); }
    static constexpr QT pair_density(const BQ &U, const BQ &Y) { return hestenes::pair_density(U, Y); }
    static constexpr BQ module_product(const BQ &U, const QT &k, bool conj_k = false) { return hestenes::module_product(U, k, conj_k); }
    static constexpr QT qconj(const QT &k) { return hestenes::qconj(k); }
};

} // namespace hestenes
} // namespace mv
} // namespace mrcpp
