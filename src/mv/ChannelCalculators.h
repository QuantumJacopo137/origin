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

/** @file ChannelCalculators.h
 *  @brief Linear combination of multivector trees with a signed channel permutation on each term ("lazy permutation views").
 *
 * @details out = sum_i c_i * Pi_i(tree_i), where Pi_i is a SignedPerm of the channels (T, J, beta, alpha_k, ... of hestenes.h).
 * This replaces the pairs perm_tree(...) + add(...) of the drivers: no permuted copy of a tree is ever stored. The free function
 * perm_add follows add() in src/treebuilders/add.cpp (same grid refinement, transform and clean-up).
 */

#include "mv/Multivector.h"
#include "mv/algebra.h"
#include "treebuilders/TreeBuilder.h"
#include "treebuilders/TreeCalculator.h"
#include "treebuilders/WaveletAdaptor.h"
#include "trees/FunctionTree.h"
#include "utils/Printer.h"

#include <vector>

namespace mrcpp {
namespace mv {

/// One term c * Pi(tree) of perm_add
template <class T> struct PermTerm {
    double c;
    SignedPerm<T::N> P;
    FunctionTree<3, T> *tree;
};

template <class T> class PermAddCalculator final : public TreeCalculator<3, T> {
public:
    explicit PermAddCalculator(const std::vector<PermTerm<T>> &t)
            : terms(t) {}

private:
    std::vector<PermTerm<T>> terms;

    void calcNode(MWNode<3, T> &node_o) override {
        node_o.zeroCoefs();
        const NodeIndex<3> &idx = node_o.getNodeIndex();
        T *coefs_o = node_o.getCoefs();
        for (const PermTerm<T> &t : this->terms) {
            const MWNode<3, T> &node_i = t.tree->getNode(idx); // generates missing nodes
            const T *coefs_i = node_i.getCoefs();
            const int n_coefs = node_i.getNCoefs();
            for (int j = 0; j < n_coefs; j++) {
                for (int ch = 0; ch < T::N; ch++) coefs_o[j][t.P.idx[ch]] += t.c * t.P.sign[ch] * coefs_i[j][ch];
            }
        }
        node_o.setHasCoefs();
        node_o.calcNorms();
    }
};

/** @brief out = sum_i c_i Pi_i(tree_i). `out` must be empty. Precision as in add(): relative, wavelet norm of the output. */
template <class T> void perm_add(double prec, FunctionTree<3, T> &out, const std::vector<PermTerm<T>> &terms, int maxIter = -1, bool absPrec = false) {
    for (const PermTerm<T> &t : terms)
        if (out.getMRA() != t.tree->getMRA()) MSG_ABORT("Incompatible MRA");
    const int maxScale = out.getMRA().getMaxScale();
    TreeBuilder<3, T> builder;
    WaveletAdaptor<3, T> adaptor(prec, maxScale, absPrec);
    PermAddCalculator<T> calculator(terms);
    builder.build(out, calculator, adaptor, maxIter);
    out.mwTransform(BottomUp);
    out.calcSquareNorm();
    for (const PermTerm<T> &t : terms) t.tree->deleteGenerated();
}

} // namespace mv
} // namespace mrcpp
