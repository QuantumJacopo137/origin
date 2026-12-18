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

/** @file QuatPairKernels.h
 *  @brief The three 1B/1H optimisations for the 2q layout (an orbital is a pair of quaternion trees (L, S)): lazy signed permutations,
 *  dot and pair densities, and the fused free Dirac operator, all in one pass and without permuted tree copies.
 *
 * @details 2q module form (q_L, q_S): X = (L, S) with L, S in Even30 (4 real channels each).
 *   Lazy permutations   perm_add<Quaternion> of ChannelCalculators.h already works for N = 4 (SignedPerm<4>): nothing new is needed,
 *                       qq_dirac_perm(k) and qq_conj_perm are the two permutations the 2q drivers use.
 *   dot_density_qq      n = g(L1, L2) + g(S1, S2)                      real tree   (replaces conj-copy, 2 products, 1 add)
 *   pair_density_qq     k = conj(L1) L2 + conj(S1) S2                  quaternion tree (replaces conj-copy, 2 products, 1 add)
 *   apply_dirac_qq      (outL, outS) = a [ (h0 + shift) (gL, gS) ]    with  outL = (M0 + shift) gL + c sum_k P_k d_k gS,
 *                       outS = (shift - M0) gS + c sum_k P_k d_k gL,  P_k = left multiplication by the Hamilton unit u_k (qq_dirac_perm)
 * The old kernels (permuted tree copies, add(), multiply()) stay in benchmarks/mv/b_qq_*.cpp and in tests/mv/mv_qq_parity.cpp, which compares
 * old and new on the same trees. Grids follow multiply() and apply(DerivativeOperator): refinement by the wavelet norm of the output, respectively
 * the grid of the differentiated tree plus the operator bandwidth (then added to the other row on the union grid; see apply_dirac_row_qq).
 */

#include "mv/ChannelCalculators.h"
#include "mv/Multivector.h"
#include "operators/DerivativeOperator.h"
#include "treebuilders/CopyAdaptor.h"
#include "treebuilders/DefaultCalculator.h"
#include "treebuilders/DerivativeCalculator.h"
#include "treebuilders/SplitAdaptor.h"
#include "treebuilders/TreeBuilder.h"
#include "treebuilders/TreeCalculator.h"
#include "treebuilders/WaveletAdaptor.h"
#include "trees/FunctionTree.h"
#include "trees/FunctionTreeVector.h"
#include "utils/Printer.h"

#include <array>
#include <memory>
#include <type_traits>

namespace mrcpp {
namespace mv {

using QuatTree = FunctionTree<3, Quaternion>;

/// Hamilton units i, j, k of the module form (hestenes::to_storage) as signed Even30 blades, for k = x, y, z: i = -e23, j = +e13, k = -e12.
/// This matches bench::embed_2q (hestenes::module_of): the 4c term c alpha.p maps to (L, S) -> (c sum_k u_k d_k S, c sum_k u_k d_k L).
/// (The legacy drivers b_qq_*.cpp use their own table e_x = -e12, e_y = -e13, e_z = -e23, valid only with their own start guess.)
inline constexpr std::array<unsigned, 3> qq_unit = {0b110, 0b101, 0b011};
inline constexpr std::array<int, 3> qq_unit_sign = {-1, 1, -1};
/// Channel map of q -> u_k q, u_k the Hamilton unit of direction k (the 2q Dirac operator: alpha.p -> sum_k u_k d_k, swapping L and S)
constexpr SignedPerm<4> qq_dirac_perm(int k) { return left_mult<Even30>(qq_unit[k], qq_unit_sign[k]); }
/// Identity channel map (plain linear combinations through perm_add)
inline constexpr SignedPerm<4> qq_id_perm = [] {
    SignedPerm<4> P;
    for (int i = 0; i < 4; i++) {
        P.idx[i] = i;
        P.sign[i] = 1;
    }
    return P;
}();
/// Channel map of the quaternion conjugate
inline constexpr SignedPerm<4> qq_conj_perm = [] {
    SignedPerm<4> P;
    for (int i = 0; i < 4; i++) {
        P.idx[i] = i;
        P.sign[i] = conj_table<Even30>.sgn[i];
    }
    return P;
}();

/// Kind of bilinear map on two (L, S) pairs
enum class QQBilinear { Dot, Pair };

template <QQBilinear K> class QuatPairDensityCalculator final : public TreeCalculator<3, std::conditional_t<K == QQBilinear::Dot, double, Quaternion>> {
public:
    using Tout = std::conditional_t<K == QQBilinear::Dot, double, Quaternion>;
    QuatPairDensityCalculator(QuatTree &l1, QuatTree &s1, QuatTree &l2, QuatTree &s2)
            : trees{&l1, &s1, &l2, &s2} {}

private:
    std::array<QuatTree *, 4> trees;

    void calcNode(MWNode<3, Tout> &node_o) override {
        const NodeIndex<3> &idx = node_o.getNodeIndex();
        Tout *coefs_o = node_o.getCoefs();
        MWNode<3, Quaternion> nodes[4] = {this->trees[0]->getNode(idx), this->trees[1]->getNode(idx), this->trees[2]->getNode(idx), this->trees[3]->getNode(idx)}; // copies (generate missing nodes)
        for (auto &n : nodes) {
            n.mwTransform(Reconstruction);
            n.cvTransform(Forward);
        }
        const Quaternion *l1 = nodes[0].getCoefs(), *s1 = nodes[1].getCoefs(), *l2 = nodes[2].getCoefs(), *s2 = nodes[3].getCoefs();
        const int n_coefs = nodes[0].getNCoefs();
        for (int j = 0; j < n_coefs; j++) {
            if constexpr (K == QQBilinear::Dot) {
                double s = 0.0;
                for (int ch = 0; ch < 4; ch++) s += l1[j][ch] * l2[j][ch] + s1[j][ch] * s2[j][ch];
                coefs_o[j] = s;
            } else {
                coefs_o[j] = conj(l1[j]) * l2[j] + conj(s1[j]) * s2[j];
            }
        }
        node_o.cvTransform(Backward);
        node_o.mwTransform(Compression);
        node_o.setHasCoefs();
        node_o.calcNorms();
    }
};

template <QQBilinear K> void quat_pair_bilinear(double prec, FunctionTree<3, std::conditional_t<K == QQBilinear::Dot, double, Quaternion>> &out, QuatTree &l1, QuatTree &s1, QuatTree &l2, QuatTree &s2, int maxIter = -1, bool absPrec = false) {
    using Tout = std::conditional_t<K == QQBilinear::Dot, double, Quaternion>;
    if (out.getMRA() != l1.getMRA() or out.getMRA() != s1.getMRA() or out.getMRA() != l2.getMRA() or out.getMRA() != s2.getMRA()) MSG_ABORT("Incompatible MRA");
    const int maxScale = out.getMRA().getMaxScale();
    TreeBuilder<3, Tout> builder;
    WaveletAdaptor<3, Tout> adaptor(prec, maxScale, absPrec);
    QuatPairDensityCalculator<K> calculator(l1, s1, l2, s2);
    builder.build(out, calculator, adaptor, maxIter);
    out.mwTransform(BottomUp);
    out.calcSquareNorm();
    l1.deleteGenerated();
    s1.deleteGenerated();
    l2.deleteGenerated();
    s2.deleteGenerated();
}

/// out = g(L1, L2) + g(S1, S2) (real density; (L1, S1) = (L2, S2) gives the density of one orbital)
inline void dot_density_qq(double prec, FunctionTree<3, double> &out, QuatTree &l1, QuatTree &s1, QuatTree &l2, QuatTree &s2) { quat_pair_bilinear<QQBilinear::Dot>(prec, out, l1, s1, l2, s2); }
/// out = conj(L1) L2 + conj(S1) S2 (transition density, one quaternion tree)
inline void pair_density_qq(double prec, QuatTree &out, QuatTree &l1, QuatTree &s1, QuatTree &l2, QuatTree &s2) { quat_pair_bilinear<QQBilinear::Pair>(prec, out, l1, s1, l2, s2); }

/// One output row of the Dirac operator: co = a_self * self + a_kin * sum_k P_k (d_k deriv), derivatives by the banded DerivativeCalculator
class QuatDiracRowCalculator final : public TreeCalculator<3, Quaternion> {
public:
    QuatDiracRowCalculator(DerivativeOperator<3> &D, QuatTree &self, QuatTree &deriv, double a_self, double a_kin)
            : selfTree(&self)
            , cSelf(a_self)
            , cKin(a_kin) {
        for (int k = 0; k < 3; k++) {
            der[k] = std::make_unique<DerivativeCalculator<3, Quaternion>>(k, D, deriv);
            kperm[k] = qq_dirac_perm(k);
        }
    }

private:
    QuatTree *selfTree;
    double cSelf, cKin;
    std::array<std::unique_ptr<DerivativeCalculator<3, Quaternion>>, 3> der;
    std::array<SignedPerm<4>, 3> kperm;

    void calcNode(MWNode<3, Quaternion> &node_o) override {
        Quaternion *co = node_o.getCoefs();
        const int n = node_o.getNCoefs();
        if (this->cSelf == 0.0) {
            for (int j = 0; j < n; j++) co[j] = Quaternion(0.0);
        } else {
            const MWNode<3, Quaternion> &node_f = this->selfTree->getNode(node_o.getNodeIndex()); // generates missing nodes
            const Quaternion *cf = node_f.getCoefs();
            for (int j = 0; j < n; j++) co[j] = this->cSelf * cf[j];
        }
        for (int k = 0; k < 3; k++) {
            MWNode<3, Quaternion> scratch(node_o, true, false); // coefficient array only; the derivative zeroes it
            this->der[k]->calcNode(scratch);
            const Quaternion *cd = scratch.getCoefs();
            const SignedPerm<4> &P = this->kperm[k];
            for (int j = 0; j < n; j++) {
                for (int ch = 0; ch < 4; ch++) co[j][P.idx[ch]] += this->cKin * P.sign[ch] * cd[j][ch];
            }
        }
        node_o.setHasCoefs();
        node_o.calcNorms();
    }
};

/** @brief out = a_self * self + a_kin * sum_k P_k d_k deriv. `out` must be empty.
 *
 * @details Two passes, one scratch tree. The derivative part is built on the grid of `deriv` plus the operator bandwidth (as the library
 * apply() of a DerivativeOperator does), then added to a_self * self on the union grid (exact, no refinement).
 * The derivative must NOT be evaluated on the union grid: where `self` is finer than `deriv`, the ABGV jump terms at the leaf faces of
 * `deriv` would be resolved on the finer cells, a different (and much larger) discrete derivative. With self != deriv (2q: L and S rows)
 * this broke the Helmholtz iteration for heavy nuclei (H-like Z = 80 diverged, Z = 10 converged below the Dirac energy).
 */
inline void apply_dirac_row_qq(QuatTree &out, DerivativeOperator<3> &D, QuatTree &self, QuatTree &deriv, double a_self, double a_kin) {
    if (out.getMRA() != self.getMRA() or out.getMRA() != deriv.getMRA()) MSG_ABORT("Incompatible MRA");
    TreeBuilder<3, Quaternion> builder;
    const int maxScale = out.getMRA().getMaxScale();
    SplitAdaptor<3, Quaternion> apply_adaptor(maxScale, false); // splits no nodes
    DefaultCalculator<3, Quaternion> pre_calculator;

    // pass 1: kin = a_kin sum_k P_k d_k deriv on the grid of deriv plus the bandwidth
    QuatTree kin(out.getMRA());
    {
        D.calcBandWidths(1.0); // fixed 0 or 1 for derivatives
        int bw[3];
        for (int d = 0; d < 3; d++) bw[d] = D.getMaxBandWidth();
        CopyAdaptor<3, Quaternion> pre_adaptor(deriv, maxScale, bw);
        builder.build(kin, pre_calculator, pre_adaptor, -1);
        QuatDiracRowCalculator calc(D, deriv, deriv, 0.0, a_kin);
        builder.build(kin, calc, apply_adaptor, 0);
        D.clearBandWidths();
        kin.mwTransform(BottomUp);
        kin.calcSquareNorm();
        deriv.deleteGenerated();
    }
    // pass 2: out = a_self * self + kin on the union grid
    {
        int bw0[3] = {0, 0, 0};
        FunctionTreeVector<3, Quaternion> grids;
        grids.push_back(std::make_tuple(1.0, &self));
        grids.push_back(std::make_tuple(1.0, &kin));
        CopyAdaptor<3, Quaternion> pre_adaptor(grids, maxScale, bw0);
        builder.build(out, pre_calculator, pre_adaptor, -1);
        PermAddCalculator<Quaternion> add_calc({{a_self, qq_id_perm, &self}, {1.0, qq_id_perm, &kin}});
        builder.build(out, add_calc, apply_adaptor, 0);
        out.mwTransform(BottomUp);
        out.calcSquareNorm();
        self.deleteGenerated();
        kin.deleteGenerated();
    }
}

/** @brief (outL, outS) = a (h0 + shift) (gL, gS), h0 = M0 beta + c alpha.p in the 2q module form (the fused version of the old two-row apply_row). Outputs must be empty. */
inline void apply_dirac_qq(QuatTree &outL, QuatTree &outS, DerivativeOperator<3> &D, QuatTree &gL, QuatTree &gS, double M0, double shift, double c, double a = 1.0) {
    apply_dirac_row_qq(outL, D, gL, gS, a * (M0 + shift), a * c);
    apply_dirac_row_qq(outS, D, gS, gL, a * (shift - M0), a * c);
}

} // namespace mv
} // namespace mrcpp
