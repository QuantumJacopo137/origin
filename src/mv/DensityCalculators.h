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

/** @file DensityCalculators.h
 *  @brief Bilinear products of Dirac-Hestenes spinors with small outputs (point formulas in hestenes.h).
 *
 * @details Copies of MixedProductCalculator (values from cvTransform(Forward), product, Backward, Compression) with a different
 * pointwise formula:
 *   DotDensity     BQ, BQ -> double : g(X, Y)                      8 multiplications per point (a full product needs 64)
 *   PairDensity    BQ, BQ -> QT     : k(U, Y) of the Kramers pair  32 multiplications
 *   ModuleProduct  BQ, QT -> BQ     : U (x) k                      32 multiplications
 * The output grid is built as in multiply(): refinement by the wavelet norm of the output.
 */

#include "mv/Multivector.h"
#include "mv/hestenes.h"
#include "treebuilders/TreeBuilder.h"
#include "treebuilders/TreeCalculator.h"
#include "treebuilders/WaveletAdaptor.h"
#include "trees/FunctionTree.h"
#include "utils/Printer.h"

namespace mrcpp {
namespace mv {

enum class Bilinear { Dot, Pair, Module, ModuleConj };

/// Output type of each bilinear map
template <Bilinear K> struct BilinearOut;
template <> struct BilinearOut<Bilinear::Dot> { using type = double; };
template <> struct BilinearOut<Bilinear::Pair> { using type = Quaternion; };
template <> struct BilinearOut<Bilinear::Module> { using type = Biquaternion; };
template <> struct BilinearOut<Bilinear::ModuleConj> { using type = Biquaternion; };

/// Second input type: BQ for Dot and Pair, QT for the module products (first input is always BQ)
template <Bilinear K> struct BilinearIn2 { using type = Biquaternion; };
template <> struct BilinearIn2<Bilinear::Module> { using type = Quaternion; };
template <> struct BilinearIn2<Bilinear::ModuleConj> { using type = Quaternion; };

template <Bilinear K, class Pk = hestenes::HestenesPacking> class BilinearCalculator final : public TreeCalculator<3, typename BilinearOut<K>::type> {
public:
    using Tout = typename BilinearOut<K>::type;
    using Tin2 = typename BilinearIn2<K>::type;
    BilinearCalculator(FunctionTree<3, Biquaternion> &a, FunctionTree<3, Tin2> &b)
            : aTree(&a)
            , bTree(&b) {}

private:
    FunctionTree<3, Biquaternion> *aTree;
    FunctionTree<3, Tin2> *bTree;

    void calcNode(MWNode<3, Tout> &node_o) override {
        const NodeIndex<3> &idx = node_o.getNodeIndex();
        Tout *coefs_o = node_o.getCoefs();
        MWNode<3, Biquaternion> node_a = this->aTree->getNode(idx); // copy (generates missing nodes)
        MWNode<3, Tin2> node_b = this->bTree->getNode(idx);
        node_a.mwTransform(Reconstruction);
        node_a.cvTransform(Forward);
        node_b.mwTransform(Reconstruction);
        node_b.cvTransform(Forward);
        const Biquaternion *ca = node_a.getCoefs();
        const Tin2 *cb = node_b.getCoefs();
        const int n_coefs = node_a.getNCoefs();
        for (int j = 0; j < n_coefs; j++) {
            if constexpr (K == Bilinear::Dot) coefs_o[j] = hestenes::g(ca[j], cb[j]);
            else if constexpr (K == Bilinear::Pair) coefs_o[j] = Pk::pair_density(ca[j], cb[j]);
            else if constexpr (K == Bilinear::Module) coefs_o[j] = Pk::module_product(ca[j], cb[j], false);
            else coefs_o[j] = Pk::module_product(ca[j], cb[j], true);
        }
        node_o.cvTransform(Backward);
        node_o.mwTransform(Compression);
        node_o.setHasCoefs();
        node_o.calcNorms();
    }
};

template <Bilinear K, class Pk = hestenes::HestenesPacking> void bilinear(double prec, FunctionTree<3, typename BilinearOut<K>::type> &out, FunctionTree<3, Biquaternion> &a, FunctionTree<3, typename BilinearIn2<K>::type> &b, int maxIter = -1, bool absPrec = false) {
    using Tout = typename BilinearOut<K>::type;
    if (out.getMRA() != a.getMRA() or out.getMRA() != b.getMRA()) MSG_ABORT("Incompatible MRA");
    const int maxScale = out.getMRA().getMaxScale();
    TreeBuilder<3, Tout> builder;
    WaveletAdaptor<3, Tout> adaptor(prec, maxScale, absPrec);
    BilinearCalculator<K, Pk> calculator(a, b);
    builder.build(out, calculator, adaptor, maxIter);
    out.mwTransform(BottomUp);
    out.calcSquareNorm();
    a.deleteGenerated();
    b.deleteGenerated();
}

/// out = g(X, Y) (real density; X = Y gives n_X)
inline void dot_density(double prec, FunctionTree<3, double> &out, FunctionTree<3, Biquaternion> &X, FunctionTree<3, Biquaternion> &Y) { bilinear<Bilinear::Dot>(prec, out, X, Y); }
/// out = k(U, Y) = [h(U,Y)]_J - e2 [h(TU,Y)]_J, stored as Even30 (hestenes::to_storage)
template <class Pk = hestenes::HestenesPacking> inline void pair_density(double prec, FunctionTree<3, Quaternion> &out, FunctionTree<3, Biquaternion> &U, FunctionTree<3, Biquaternion> &Y) { bilinear<Bilinear::Pair, Pk>(prec, out, U, Y); }
/// out = U (x) k  (k replaced by its quaternion conjugate if conj_k)
template <class Pk = hestenes::HestenesPacking> inline void module_product(double prec, FunctionTree<3, Biquaternion> &out, FunctionTree<3, Biquaternion> &U, FunctionTree<3, Quaternion> &k, bool conj_k = false) {
    if (conj_k) bilinear<Bilinear::ModuleConj, Pk>(prec, out, U, k);
    else bilinear<Bilinear::Module, Pk>(prec, out, U, k);
}

} // namespace mv
} // namespace mrcpp
