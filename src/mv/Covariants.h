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

/** @file Covariants.h
 *  @brief All real bilinear covariants psi^dagger M psi of a Dirac-Hestenes (or biquaternion) spinor tree in ONE pass.
 *
 * @details For a Hermitian, complex-linear M the real density is c_M(x) = Re psi^dagger M psi = g(X, M X), where M is a signed
 * permutation of the 8 channels (alpha_k, beta, Sigma_k, gamma5, ... are all built from the existing `Pk::alpha_perm`, `Pk::beta_perm`,
 * `Pk::i_perm` tables by compose()). Only the 16 Hermitian matrices of the 4x4 algebra give a real density; the rest are complex.
 *
 * Why this is cheap (no existing file is touched; this header only reuses TreeBuilder, WaveletAdaptor and the packing tables):
 *   - ONE input tree is read, ONE node copy, ONE Reconstruction + cvTransform(Forward) per node (a chain of dot_density(X, perm_tree(M X))
 *     calls would build one permuted tree and do two transforms per covariant).
 *   - The output is ONE tree with N channels (Quaternion for N <= 4, Biquaternion for N <= 8), ONE backward transform and ONE adaptor
 *     pass; the N densities share a grid.
 *   - Each covariant is reduced at compile time to its distinct products X_a X_b (a <= b): M is symmetric, so the 8 products of
 *     g(X, M X) collapse to 4 multiplications when M moves channels in pairs, and stay 8 when M is diagonal (e.g. rho). Measured count in
 *     the Hestenes packing: 44 multiplications per point for DiracSetA and 36 for DiracSetB, against 64 for eight separate g(X, M X).
 * Sets (compile-time lists of M):
 *   CurrentSet   N = 4 : 1, alpha_1..3                        -> rho, j     (output Quaternion)
 *   DiracSetA    N = 8 : 1, alpha_1..3, beta, Sigma_1..3      -> rho, j, scalar psi^dagger beta psi, spin density (output Biquaternion)
 *   DiracSetB    N = 8 : gamma5, i beta gamma5, i beta alpha_k, beta Sigma_k  (the other 8 Hermitian matrices)
 * Output channel c holds the c-th matrix of the set. Sigma_k = -i alpha_i alpha_j (cyclic), gamma5 = alpha_1 Sigma_1, with the Dirac-Pauli
 * matrices; the signs are checked against explicit 4x4 matrices in tests/mv/mv_covariants.cpp for both packings.
 *   CovariantPackSet N = 8 : packed covariants Pi = s + J^k sigma_k + K^k I sigma_k + p I (convention G), see below.
 * Not covered: transition densities psi_a^dagger M psi_b (complex) and the Kramers partner T psi (use perm_add with T_perm).
 */

#include "mv/DensityCalculators.h"
#include "mv/Multivector.h"
#include "mv/hestenes.h"
#include "treebuilders/TreeBuilder.h"
#include "treebuilders/TreeCalculator.h"
#include "treebuilders/grid.h"
#include "treebuilders/WaveletAdaptor.h"
#include "trees/FunctionTree.h"
#include "utils/Printer.h"

#include <array>
#include <cmath>
#include <type_traits>

namespace mrcpp {
namespace mv {

// ---------------------------------------------------------------------------------------------------------------------------------
// Compile-time reduction: g(X, M X) = sum_t c_t X[a_t] X[b_t], a_t <= b_t, zero coefficients dropped (an anti-Hermitian M gives nothing)
// ---------------------------------------------------------------------------------------------------------------------------------
struct QTerm {
    int a = 0, b = 0;
    double c = 0.0;
};
struct QuadForm {
    int n = 0;
    std::array<QTerm, 8> t{};
};
constexpr QuadForm reduce_form(const SignedPerm<8> &M) {
    double acc[8][8] = {};
    for (int ch = 0; ch < 8; ch++) {
        const int a = ch < M.idx[ch] ? ch : M.idx[ch];
        const int b = ch < M.idx[ch] ? M.idx[ch] : ch;
        acc[a][b] += M.sign[ch];
    }
    QuadForm f;
    for (int a = 0; a < 8; a++)
        for (int b = a; b < 8; b++)
            if (acc[a][b] != 0.0) f.t[f.n++] = {a, b, acc[a][b]};
    return f;
}
constexpr double eval_form(const QuadForm &f, const Biquaternion &x) {
    double s = 0.0;
    for (int k = 0; k < f.n; k++) s += f.t[k].c * x[f.t[k].a] * x[f.t[k].b];
    return s;
}
constexpr SignedPerm<8> negated(SignedPerm<8> p) {
    for (int i = 0; i < 8; i++) p.sign[i] = -p.sign[i];
    return p;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Sets of matrices (operator order: compose(f, g) = g after f)
// ---------------------------------------------------------------------------------------------------------------------------------
template <class Pk = hestenes::HestenesPacking> struct CovariantMatrices {
    static constexpr SignedPerm<8> a1 = Pk::alpha_perm[0], a2 = Pk::alpha_perm[1], a3 = Pk::alpha_perm[2];
    static constexpr SignedPerm<8> ni = negated(Pk::i_perm);
    static constexpr SignedPerm<8> S1 = compose(compose(a3, a2), ni); // -i a2 a3
    static constexpr SignedPerm<8> S2 = compose(compose(a1, a3), ni); // -i a3 a1
    static constexpr SignedPerm<8> S3 = compose(compose(a2, a1), ni); // -i a1 a2
    static constexpr SignedPerm<8> g5 = compose(S1, a1);              // a1 Sigma_1
    static constexpr SignedPerm<8> ibg5 = compose(compose(g5, Pk::beta_perm), Pk::i_perm);
};

template <class Pk = hestenes::HestenesPacking> struct CurrentSet {
    using Out = Quaternion;
    static constexpr int N = 4;
    static constexpr std::array<SignedPerm<8>, 4> M = {Pk::id_perm, Pk::alpha_perm[0], Pk::alpha_perm[1], Pk::alpha_perm[2]};
};
template <class Pk = hestenes::HestenesPacking> struct DiracSetA {
    using C = CovariantMatrices<Pk>;
    using Out = Biquaternion;
    static constexpr int N = 8;
    static constexpr std::array<SignedPerm<8>, 8> M = {Pk::id_perm, Pk::alpha_perm[0], Pk::alpha_perm[1], Pk::alpha_perm[2], Pk::beta_perm, C::S1, C::S2, C::S3};
};
template <class Pk = hestenes::HestenesPacking> struct DiracSetB {
    using C = CovariantMatrices<Pk>;
    using Out = Biquaternion;
    static constexpr int N = 8;
    static constexpr std::array<SignedPerm<8>, 8> M = {
        C::g5,
        C::ibg5,
        compose(compose(C::a1, Pk::beta_perm), Pk::i_perm), // i beta alpha_1
        compose(compose(C::a2, Pk::beta_perm), Pk::i_perm),
        compose(compose(C::a3, Pk::beta_perm), Pk::i_perm),
        compose(C::S1, Pk::beta_perm), // beta Sigma_k
        compose(C::S2, Pk::beta_perm),
        compose(C::S3, Pk::beta_perm)};
};

template <class Set> constexpr std::array<QuadForm, Set::N> make_forms() {
    std::array<QuadForm, Set::N> f{};
    for (int c = 0; c < Set::N; c++) f[c] = reduce_form(Set::M[c]);
    return f;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Calculator and free function
// ---------------------------------------------------------------------------------------------------------------------------------
template <class Set> class CovariantCalculator final : public TreeCalculator<3, typename Set::Out> {
public:
    using Tout = typename Set::Out;
    static_assert(Set::N <= Tout::N, "more covariants than output channels");
    explicit CovariantCalculator(FunctionTree<3, Biquaternion> &x)
            : xTree(&x) {}

private:
    FunctionTree<3, Biquaternion> *xTree;
    static constexpr std::array<QuadForm, Set::N> forms = make_forms<Set>();

    void calcNode(MWNode<3, Tout> &node_o) override {
        Tout *coefs_o = node_o.getCoefs();
        MWNode<3, Biquaternion> node_x = this->xTree->getNode(node_o.getNodeIndex()); // copy (generates missing nodes)
        node_x.mwTransform(Reconstruction);
        node_x.cvTransform(Forward);
        const Biquaternion *cx = node_x.getCoefs();
        const int n_coefs = node_x.getNCoefs();
        for (int j = 0; j < n_coefs; j++) {
            Tout r; // zero-initialised: unused channels stay 0
            for (int c = 0; c < Set::N; c++) r[c] = eval_form(forms[c], cx[j]);
            coefs_o[j] = r;
        }
        node_o.cvTransform(Backward);
        node_o.mwTransform(Compression);
        node_o.setHasCoefs();
        node_o.calcNorms();
    }
};

/** @brief out[c] = Re psi^dagger M_c psi for the matrices of `Set`, all in one pass. `out` must be empty; precision as in multiply(): wavelet norm of the output.
 *
 * @details With `fromGrid` the grid of X is copied into `out` first, so the adaptor starts from the refinement of the spinor and not from the root nodes
 * (a guard against under-refinement of the small slots at a tiny nucleus; the precision is relative to the whole output, which its largest channel dominates).
 */
template <class Set> void covariants(double prec, FunctionTree<3, typename Set::Out> &out, FunctionTree<3, Biquaternion> &X, int maxIter = -1, bool absPrec = false, bool fromGrid = false) {
    using Tout = typename Set::Out;
    if (out.getMRA() != X.getMRA()) MSG_ABORT("Incompatible MRA");
    if constexpr (std::is_same<Tout, Biquaternion>::value) {
        if (fromGrid) copy_grid(out, X);
    } else if (fromGrid) {
        MSG_ABORT("fromGrid needs a Biquaternion output");
    }
    const int maxScale = out.getMRA().getMaxScale();
    TreeBuilder<3, Tout> builder;
    WaveletAdaptor<3, Tout> adaptor(prec, maxScale, absPrec);
    CovariantCalculator<Set> calculator(X);
    builder.build(out, calculator, adaptor, maxIter);
    out.mwTransform(BottomUp);
    out.calcSquareNorm();
    X.deleteGenerated();
}

/// out = (rho, j_x, j_y, j_z) in the four channels of a Quaternion tree
template <class Pk = hestenes::HestenesPacking> inline void current_density(double prec, FunctionTree<3, Quaternion> &out, FunctionTree<3, Biquaternion> &X) { covariants<CurrentSet<Pk>>(prec, out, X); }

// ---------------------------------------------------------------------------------------------------------------------------------
// Packed covariants Pi (for plotting only): s, -J, K and p in the eight slots of an even multivector, convention "G":
//   Pi = s + J^k sigma_k + K^k (I sigma_k) + p I,   sigma_k = gamma_k gamma_0,   stored in the Even13 blades 1, g01, g02, g03, g12, g13, g23, I.
//   slot 0: s   slots 1..3: -J^x, -J^y, -J^z   slot 4: -K^z   slot 5: +K^y   slot 6: -K^x   slot 7: p_H = sigma_beta p_code
// p_H is the I-coefficient of psi psi~ (Hestenes: psi psi~ = rho e^{I beta}); p_code = Re psi^dagger i beta gamma5 psi (DiracSetB channel 1).
// ---------------------------------------------------------------------------------------------------------------------------------
namespace pack_detail {
/// Quadratic form of the scalar part of psi~ psi in the Even13 channels: a0^2 - (a1^2 + a2^2 + a3^2) + (a4^2 + a5^2 + a6^2) - a7^2
constexpr QuadForm scalar_form() {
    QuadForm f;
    const double sg[8] = {1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0};
    for (int a = 0; a < 8; a++) f.t[f.n++] = {a, a, sg[a]};
    return f;
}
/// Quadratic form of the I-coefficient of psi psi~: 2 a0 a7 - 2 (a1 a6 - a2 a5 + a3 a4)
constexpr QuadForm pseudoscalar_form() {
    QuadForm f;
    f.t[f.n++] = {0, 7, 2.0};
    f.t[f.n++] = {1, 6, -2.0};
    f.t[f.n++] = {2, 5, 2.0};
    f.t[f.n++] = {3, 4, -2.0};
    return f;
}
/// +1 if a equals sign * b term by term (both sorted by (a, b), as reduce_form produces them), else 0
constexpr bool form_equals(const QuadForm &x, const QuadForm &y, double sign) {
    if (x.n != y.n) return false;
    for (int k = 0; k < x.n; k++) {
        if (x.t[k].a != y.t[k].a or x.t[k].b != y.t[k].b or x.t[k].c != sign * y.t[k].c) return false;
    }
    return true;
}
/// sigma_beta with p_H = sigma_beta p_code, fixed at compile time from the Hestenes packing (the covariants are physical, so it holds for every packing)
constexpr double find_sigma_beta() {
    const QuadForm p_code = reduce_form(CovariantMatrices<hestenes::HestenesPacking>::ibg5);
    if (form_equals(p_code, pseudoscalar_form(), 1.0)) return 1.0;
    if (form_equals(p_code, pseudoscalar_form(), -1.0)) return -1.0;
    return 0.0; // neither: the packing tables are inconsistent with psi psi~ (caught by the static_assert below)
}
} // namespace pack_detail

/// p_H = sigma_beta p_code (closes the open sign of beta against Hestenes' psi psi~ = rho e^{I beta})
inline constexpr double sigma_beta = pack_detail::find_sigma_beta();
static_assert(sigma_beta != 0.0, "p_code is not +-(I-part of psi psi~): the packing tables and the Hestenes convention disagree");
static_assert(pack_detail::form_equals(reduce_form(hestenes::HestenesPacking::beta_perm), pack_detail::scalar_form(), 1.0), "s_code is not the scalar part of psi~ psi");

template <class Pk = hestenes::HestenesPacking> struct CovariantPackSet {
    using C = CovariantMatrices<Pk>;
    using Out = Biquaternion;
    static constexpr int N = 8;
    static constexpr std::array<SignedPerm<8>, 8> M = {
        Pk::beta_perm,                                                    // s
        negated(Pk::alpha_perm[0]), negated(Pk::alpha_perm[1]), negated(Pk::alpha_perm[2]), // -J
        negated(C::S3),                                                   // -K^z
        C::S2,                                                            // +K^y
        negated(C::S1),                                                   // -K^x
        sigma_beta > 0.0 ? C::ibg5 : negated(C::ibg5)};                   // p_H
};

/// Pi at one point from the eight channels of a spinor (the same quadratic forms the tree pass uses)
template <class Pk = hestenes::HestenesPacking> constexpr Biquaternion covariant_pack_point(const Biquaternion &x) {
    constexpr std::array<QuadForm, 8> forms = make_forms<CovariantPackSet<Pk>>();
    Biquaternion r;
    for (int c = 0; c < 8; c++) r[c] = eval_form(forms[c], x);
    return r;
}

/** @brief Pi = packed covariants of one spinor tree (any packing Pk), for plotting. `out` must be empty.
 *
 * @details One pass of eight quadratic forms. The grid of X is copied first (a cheap guard against under-refinement at a tiny nucleus,
 * because the adaptor starts from the end nodes of `out`); `prec` is relative to the whole Pi, which s dominates, so callers build Pi at 0.1 prec.
 * X must be the gauge-fixed Kramers representative (fix_kramers_gauge), since mixing it with its partner changes every slot.
 */
template <class Pk = hestenes::HestenesPacking> void covariant_pack(double prec, FunctionTree<3, Biquaternion> &out, FunctionTree<3, Biquaternion> &X, bool absPrec = false) {
    covariants<CovariantPackSet<Pk>>(prec, out, X, -1, absPrec, true);
}

/// Values at one point recovered from Pi (the ONLY place that knows the slot signs); fierz is the absolute residual | |K|^2 - K0^2 - rho^2 |
struct CovariantPoint {
    double s, p, Jx, Jy, Jz, Kx, Ky, Kz, rho, beta, J0, K0, small, fierz;
    bool masked;
};

/** @brief Unpack one point of Pi. Where J0 < maskThreshold (absolute) beta, small, K0 and fierz are NaN and `masked` is true (beta = atan2(0, 0) means nothing). */
inline CovariantPoint unpack_covariant_pack(const Biquaternion &P, double maskThreshold) {
    CovariantPoint r;
    r.s = P[0];
    r.Jx = -P[1];
    r.Jy = -P[2];
    r.Jz = -P[3];
    r.Kz = -P[4];
    r.Ky = P[5];
    r.Kx = -P[6];
    r.p = P[7];
    r.rho = std::sqrt(r.s * r.s + r.p * r.p);
    const double j2 = r.Jx * r.Jx + r.Jy * r.Jy + r.Jz * r.Jz;
    r.J0 = std::sqrt(r.rho * r.rho + j2);
    r.masked = not(r.J0 >= maskThreshold) or r.J0 <= 0.0;
    const double nan = std::nan("");
    if (r.masked) {
        r.beta = r.K0 = r.small = r.fierz = nan;
        return r;
    }
    const double jk = r.Jx * r.Kx + r.Jy * r.Ky + r.Jz * r.Kz;
    r.beta = std::atan2(r.p, r.s);
    r.K0 = jk / r.J0;
    r.small = (r.J0 - r.s) / (2.0 * r.J0);
    r.fierz = std::fabs(r.Kx * r.Kx + r.Ky * r.Ky + r.Kz * r.Kz - r.K0 * r.K0 - r.rho * r.rho);
    return r;
}

} // namespace mv
} // namespace mrcpp
