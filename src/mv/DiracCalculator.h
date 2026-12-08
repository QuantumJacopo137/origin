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

/** @file DiracCalculator.h
 *  @brief Fused free Dirac operator on a Dirac-Hestenes tree: one pass, no derivative trees, no permuted copies.
 *
 * @details out = a [ M0 X* + s X - c sum_k (alpha_k (d_k X)) J ]   (theory_hestenes.md section 3: D0 X = M X* - c sum_k g0gk (d_k X) J).
 * The three directional derivatives of every output node are computed in per-thread scratch nodes by the existing DerivativeCalculator
 * (banded version), then combined with the compile-time signed permutations of hestenes.h and the input node's own coefficients.
 * Grid: input grid plus the operator bandwidth in ALL three directions (the single derivative apply() adds it in one direction only),
 * no further refinement. The scalar `a` absorbs rescalings such as -1/c^2 or 1/(4 pi).
 */

#include "mv/Multivector.h"
#include "mv/hestenes.h"
#include "operators/DerivativeOperator.h"
#include "treebuilders/CopyAdaptor.h"
#include "treebuilders/DefaultCalculator.h"
#include "treebuilders/DerivativeCalculator.h"
#include "treebuilders/SplitAdaptor.h"
#include "treebuilders/TreeBuilder.h"
#include "treebuilders/TreeCalculator.h"
#include "trees/FunctionTree.h"
#include "utils/Printer.h"

#include <array>
#include <memory>

namespace mrcpp {
namespace mv {

template <class Pk = hestenes::HestenesPacking> class DiracCalculator final : public TreeCalculator<3, Biquaternion> {
public:
    using BQ = Biquaternion;
    DiracCalculator(DerivativeOperator<3> &D, FunctionTree<3, BQ> &in, double a_mass, double a_shift, double a_kin)
            : fTree(&in)
            , cM(a_mass)
            , cS(a_shift)
            , cK(a_kin) {
        for (int k = 0; k < 3; k++) {
            der[k] = std::make_unique<DerivativeCalculator<3, BQ>>(k, D, in);
            kperm[k] = compose(Pk::alpha_perm[k], Pk::i_perm);
        }
    }

private:
    FunctionTree<3, BQ> *fTree;
    double cM, cS, cK; // coefficients of X*, X and -(alpha_k d_k X) J
    std::array<std::unique_ptr<DerivativeCalculator<3, BQ>>, 3> der;
    std::array<SignedPerm<8>, 3> kperm;

    void calcNode(MWNode<3, BQ> &node_o) override {
        BQ *co = node_o.getCoefs();
        const int n = node_o.getNCoefs();
        const MWNode<3, BQ> &node_f = this->fTree->getNode(node_o.getNodeIndex()); // generates missing nodes
        const BQ *cf = node_f.getCoefs();
        for (int j = 0; j < n; j++) {
            BQ r;
            for (int ch = 0; ch < 8; ch++) {
                r[Pk::beta_perm.idx[ch]] += cM * Pk::beta_perm.sign[ch] * cf[j][ch];
                r[ch] += cS * cf[j][ch];
            }
            co[j] = r;
        }
        for (int k = 0; k < 3; k++) {
            MWNode<3, BQ> scratch(node_o, true, false); // coefficient array only; the derivative zeroes it
            this->der[k]->calcNode(scratch);
            const BQ *cd = scratch.getCoefs();
            const SignedPerm<8> &P = this->kperm[k];
            for (int j = 0; j < n; j++) {
                for (int ch = 0; ch < 8; ch++) co[j][P.idx[ch]] -= cK * P.sign[ch] * cd[j][ch];
            }
        }
        node_o.setHasCoefs();
        node_o.calcNorms();
    }
};

/** @brief out = a [ M0 X* + shift X - c sum_k (alpha_k d_k X) J ] in one pass (see file header). `out` must be empty. */
template <class Pk = hestenes::HestenesPacking> inline void apply_dirac(FunctionTree<3, Biquaternion> &out, DerivativeOperator<3> &D, FunctionTree<3, Biquaternion> &in, double M0, double shift, double c, double a = 1.0) {
    using BQ = Biquaternion;
    if (out.getMRA() != in.getMRA()) MSG_ABORT("Incompatible MRA");
    TreeBuilder<3, BQ> builder;
    const int maxScale = out.getMRA().getMaxScale();
    D.calcBandWidths(1.0); // fixed 0 or 1 for derivatives
    int bw[3];
    for (int d = 0; d < 3; d++) bw[d] = D.getMaxBandWidth();
    CopyAdaptor<3, BQ> pre_adaptor(in, maxScale, bw);
    DefaultCalculator<3, BQ> pre_calculator;
    builder.build(out, pre_calculator, pre_adaptor, -1);

    SplitAdaptor<3, BQ> apply_adaptor(maxScale, false); // splits no nodes
    DiracCalculator<Pk> calc(D, in, a * M0, a * shift, a * c);
    builder.build(out, calc, apply_adaptor, 0);
    D.clearBandWidths();
    out.mwTransform(BottomUp);
    out.calcSquareNorm();
    in.deleteGenerated();
}

} // namespace mv
} // namespace mrcpp
