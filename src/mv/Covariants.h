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
 * Not covered: transition densities psi_a^dagger M psi_b (complex) and the Kramers partner T psi (use perm_add with T_perm).
 */

#include "mv/DensityCalculators.h"
#include "mv/Multivector.h"
#include "mv/hestenes.h"
#include "treebuilders/TreeBuilder.h"
#include "treebuilders/TreeCalculator.h"
#include "treebuilders/WaveletAdaptor.h"
#include "trees/FunctionTree.h"
#include "utils/Printer.h"

#include <array>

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

/** @brief out[c] = Re psi^dagger M_c psi for the matrices of `Set`, all in one pass. `out` must be empty; precision as in multiply(): wavelet norm of the output. */
template <class Set> void covariants(double prec, FunctionTree<3, typename Set::Out> &out, FunctionTree<3, Biquaternion> &X, int maxIter = -1, bool absPrec = false) {
    using Tout = typename Set::Out;
    if (out.getMRA() != X.getMRA()) MSG_ABORT("Incompatible MRA");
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

} // namespace mv
} // namespace mrcpp
