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

#include "TreeCalculator.h"
#include "mv/Multivector.h"
#include "trees/FunctionTree.h"

namespace mrcpp {

/** @brief Product of a real scalar tree s and a multivector tree f: out = s * f, channel by channel.
 *
 * @details A real field (potential, density) times a multivector field needs only N multiplications per point instead of the
 * N*N of a geometric product, and the real tree needs 1/N of the memory of a multivector tree.
 */
template <int D, typename T> class MixedProductCalculator final : public TreeCalculator<D, T> {
public:
    MixedProductCalculator(FunctionTree<D, double> &s, FunctionTree<D, T> &f)
            : sTree(&s)
            , fTree(&f) {}

private:
    FunctionTree<D, double> *sTree;
    FunctionTree<D, T> *fTree;

    void calcNode(MWNode<D, T> &node_o) {
        const NodeIndex<D> &idx = node_o.getNodeIndex();
        T *coefs_o = node_o.getCoefs();
        MWNode<D, double> node_s = this->sTree->getNode(idx); // Copy node (this generates missing nodes)
        MWNode<D, T> node_f = this->fTree->getNode(idx);
        node_s.mwTransform(Reconstruction);
        node_s.cvTransform(Forward);
        node_f.mwTransform(Reconstruction);
        node_f.cvTransform(Forward);
        const double *cs = node_s.getCoefs();
        const T *cf = node_f.getCoefs();
        const int n_coefs = node_f.getNCoefs();
        for (int j = 0; j < n_coefs; j++) coefs_o[j] = cf[j] * cs[j];
        node_o.cvTransform(Backward);
        node_o.mwTransform(Compression);
        node_o.setHasCoefs();
        node_o.calcNorms();
    }
};

} // namespace mrcpp
