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

// Helpers shared by the showcase tests (tests/mv/mv_*.cpp): signed channel permutations on trees, channel norms,
// analytic Dirac 1s in the Dirac-Hestenes (1bq) packing, and the h0 operator on a 1bq tree.
#pragma once

#include "functions/AnalyticFunction.h"
#include "mv/Multivector.h"
#include "operators/ABGVOperator.h"
#include "trees/FunctionNode.h"
#include "trees/FunctionTree.h"
#include "trees/FunctionTreeVector.h"
#include "trees/TreeIterator.h"
#include "treebuilders/add.h"
#include "treebuilders/apply.h"
#include "treebuilders/grid.h"
#include "treebuilders/multiply.h"
#include "treebuilders/project.h"

#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <vector>

namespace mv_test {

using namespace mrcpp;
using BQ = mv::Biquaternion;
using QT = mv::Quaternion;
constexpr double c_light = 137.035999084;

/// out = signed channel permutation of in, on the same grid, at every point of every node
template <class T> void perm_tree(FunctionTree<3, T> &in, FunctionTree<3, T> &out, const mv::SignedPerm<T::N> &P) {
    copy_grid(out, in); // copy_func alone does NOT refine
    copy_func(out, in);
    TreeIterator<3, T> it(out);
    it.setReturnGenNodes(false);
    while (it.next()) {
        MWNode<3, T> &node = it.getNode();
        if (not node.hasCoefs()) continue;
        T *c = node.getCoefs();
        for (int j = 0; j < node.getNCoefs(); j++) {
            T r;
            for (int i = 0; i < T::N; i++) r[P.idx[i]] = P.sign[i] * c[j][i];
            c[j] = r;
        }
    }
    out.calcSquareNorm();
}

/// Hermitian conjugate (reversion, plus the gamma_0 sandwich in Cl(1,3)) as a signed permutation with identity indices
template <class T> mv::SignedPerm<T::N> conj_perm() {
    mv::SignedPerm<T::N> P;
    for (int i = 0; i < T::N; i++) {
        T e;
        e[i] = 1.0;
        P.idx[i] = i;
        P.sign[i] = static_cast<int>(mv::conj(e)[i]);
    }
    return P;
}

/// reversion (blade of grade g gets sign (-1)^(g(g-1)/2)) as a signed permutation with identity indices
template <class Alg> mv::SignedPerm<Alg::N> rev_perm_alg() {
    mv::SignedPerm<Alg::N> P;
    for (int i = 0; i < Alg::N; i++) {
        int g = 0;
        for (unsigned t = Alg::blades[i]; t; t &= (t - 1)) g++;
        P.idx[i] = i;
        P.sign[i] = ((g * (g - 1) / 2) % 2 == 0) ? 1 : -1;
    }
    return P;
}

template <class T> mv::SignedPerm<T::N> rev_perm();
template <> inline mv::SignedPerm<BQ::N> rev_perm<BQ>() { return rev_perm_alg<mv::Even13>(); }
template <> inline mv::SignedPerm<QT::N> rev_perm<QT>() { return rev_perm_alg<mv::Even30>(); }

/// copy of t with only the listed channels kept (same grid); returns the squared norm of the kept channels
template <class T> double channel_sq(FunctionTree<3, T> &t, std::initializer_list<int> keep) {
    FunctionTree<3, T> k(t.getMRA());
    copy_grid(k, t);
    copy_func(k, t);
    TreeIterator<3, T> it(k);
    it.setReturnGenNodes(false);
    while (it.next()) {
        MWNode<3, T> &node = it.getNode();
        if (not node.hasCoefs()) continue;
        T *c = node.getCoefs();
        for (int j = 0; j < node.getNCoefs(); j++) {
            T r;
            for (int i : keep) r[i] = c[j][i];
            c[j] = r;
        }
        node.calcNorms(); // node norms are cached: recompute after editing coefficients
    }
    k.calcSquareNorm();
    return k.getSquareNorm();
}

/// largest absolute coefficient value over all channels in the listed set (max-norm proxy, scaling+wavelet coefficients)
template <class T> double channel_maxabs(FunctionTree<3, T> &t, std::initializer_list<int> keep) {
    double m = 0.0;
    TreeIterator<3, T> it(t);
    it.setReturnGenNodes(false);
    while (it.next()) {
        MWNode<3, T> &node = it.getNode();
        if (not node.hasCoefs()) continue;
        T *c = node.getCoefs();
        for (int j = 0; j < node.getNCoefs(); j++)
            for (int i : keep) m = std::max(m, std::abs(c[j][i]));
    }
    return m;
}

template <class T> void lincomb(double prec, FunctionTree<3, T> &out, const std::vector<std::pair<double, FunctionTree<3, T> *>> &terms) {
    FunctionTreeVector<3, T> v;
    for (auto &t : terms) v.push_back({T(t.first), t.second});
    add(prec, out, v);
}

/// out = (h0 + shiftE) g on a 1bq tree: h0 g = M g0 g g0 - c sum_k sigma_k (d_k g) B   (the form coded in b_mv_hlike.cpp)
inline void apply_h0_plus(double prec, FunctionTree<3, BQ> &out, FunctionTree<3, BQ> &g, ABGVOperator<3> &D, double M, double c, double shiftE) {
    using Alg = mv::Even13;
    using Tree = FunctionTree<3, BQ>;
    constexpr auto mass = mv::sandwich<Alg>(0b0001, 0b0001);
    constexpr auto B = mv::right_mult<Alg>(0b0110, -1);
    constexpr std::array<unsigned, 3> sigma = {0b0011, 0b0101, 0b1001};
    Tree gm(g.getMRA());
    perm_tree(g, gm, mass);
    std::vector<std::unique_ptr<Tree>> keep;
    std::vector<std::pair<double, Tree *>> terms = {{M, &gm}, {shiftE, &g}};
    for (int k = 0; k < 3; k++) {
        Tree dg(g.getMRA());
        apply(dg, D, g, k);
        keep.push_back(std::make_unique<Tree>(g.getMRA()));
        perm_tree(dg, *keep.back(), mv::compose(mv::left_mult<Alg>(sigma[k]), B));
        terms.push_back({-c, keep.back().get()});
    }
    lincomb(prec, out, terms);
}

/// Rayleigh numerator <psi|(h0 + V)|psi> (scalar part), V a real tree; includes the rest energy
inline double energy_numer(double prec, FunctionTree<3, BQ> &psi, FunctionTree<3, double> &V, ABGVOperator<3> &D, double M, double c) {
    FunctionTree<3, BQ> hp(psi.getMRA()), Vp(psi.getMRA());
    apply_h0_plus(prec, hp, psi, D, M, c, 0.0);
    multiply_real(prec, Vp, V, psi);
    return dot(psi, hp)[0] + dot(psi, Vp)[0];
}

/// Analytic point-nucleus Dirac 1s (m_j = +1/2) in the Dirac-Hestenes packing, normalised to 1:
/// Psi = Y00 [ g + (f/r)(-y g01 + x g02 - z I) ], g = N r^(gam-1) e^(-Z r), f = s g   (channels 0, 1, 2, 7)
struct Dirac1s {
    double Z, c, gam, s, N;
    Dirac1s(double Z_, double c_ = c_light) : Z(Z_), c(c_) {
        gam = std::sqrt(1.0 - (Z / c) * (Z / c));
        s = std::sqrt((1.0 - gam) / (1.0 + gam));
        N = std::sqrt(std::pow(2.0 * Z, 2.0 * gam + 1.0) / ((1.0 + s * s) * std::tgamma(2.0 * gam + 1.0)));
    }
    BQ operator()(const Coord<3> &r) const {
        double rr = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        if (rr < 1e-14) rr = 1e-14;
        double g = N * std::pow(rr, gam - 1.0) * std::exp(-Z * rr);
        double Y = 1.0 / std::sqrt(4.0 * M_PI);
        double fr = s * g / rr;
        BQ m;
        m[0] = Y * g;
        m[1] = -Y * fr * r[1];
        m[2] = Y * fr * r[0];
        m[7] = -Y * fr * r[2];
        return m;
    }
    double beta_expect() const { return gam; }                      // <beta> = E/M = gamma
    double L_expect() const { return (1.0 + 2.0 * gam) / 3.0; }     // int (x j_y - y j_x) d3r
};

} // namespace mv_test
