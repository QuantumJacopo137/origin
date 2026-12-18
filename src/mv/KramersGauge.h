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

/** @file KramersGauge.h
 *  @brief Fix the Kramers gauge of the representatives of a closed-shell pair set: keep the member with J_z = +1/2.
 *
 * @details A pair (U, T U) spans a two-dimensional space; every combination U' = U c + (T U) d (c, d complex, |c|^2 + |d|^2 = 1, acting on the right
 * through the physical i) is an equally good representative. J_z = L_z + S_z about the z axis through the origin (atom or bond axis) is T-odd, so in
 * the basis (U, T U) its matrix is
 *     M = [[ z, w* ], [ w, -z ]],     z = <U| J_z U> (real),  w = <T U| J_z U>,
 * with eigenvalues +-sqrt(z^2 + |w|^2) (= +-1/2 for a state of definite Omega). The eigenvector of +lambda is the representative with Omega = +1/2.
 * What is left is a phase, a right rotation e^{i theta}; it changes none of the covariants J, K, s, p, beta (tests/mv/mv_kramers.cpp).
 * J_z U = -i (x d_y - y d_x) U + (1/2) Sigma_3 U: derivative trees (banded ABGV operator), multiplication by the coordinate trees x, y
 * (exact polynomials), and the signed permutations i_perm and Sigma_3 of Covariants.h. The packing is a template argument as everywhere in src/mv.
 */

#include "mv/ChannelCalculators.h"
#include "mv/Covariants.h"
#include "mv/KramersLinAlg.h"
#include "operators/DerivativeOperator.h"
#include "treebuilders/apply.h"
#include "treebuilders/multiply.h"
#include "treebuilders/project.h"
#include "functions/AnalyticFunction.h"
#include "trees/FunctionTree.h"
#include "utils/Printer.h"

#include <Eigen/Dense>

#include <memory>
#include <vector>

namespace mrcpp {
namespace mv {

/// J_z expectation before and after the gauge fix of one pair, and the size of the off-diagonal element |w|
struct GaugeInfo {
    double jz_before{0.0};
    double jz_after{0.0};
    double offdiag{0.0};
};

/// out = J_z U = -i (x d_y - y d_x) U + (1/2) Sigma_3 U, `out` must be empty
template <class Pk = hestenes::HestenesPacking> void apply_Jz(double prec, BTree &out, DerivativeOperator<3> &D, BTree &U) {
    const MultiResolutionAnalysis<3> &mra = U.getMRA();
    BTree dx(mra), dy(mra);
    apply(dx, D, U, 0);
    apply(dy, D, U, 1);
    FunctionTree<3, double> X(mra), Y(mra);
    AnalyticFunction<3, double> fx([](const Coord<3> &r) { return r[0]; }), fy([](const Coord<3> &r) { return r[1]; });
    project<3, double>(prec, X, fx);
    project<3, double>(prec, Y, fy);
    BTree xdy(mra), ydx(mra);
    multiply_real(prec, xdy, X, dy);
    multiply_real(prec, ydx, Y, dx);
    const SignedPerm<8> S3 = CovariantMatrices<Pk>::S3;
    // -i (x d_y - y d_x) U: the physical i is Pk::i_perm
    perm_add<Biquaternion>(prec, out, {{-1.0, Pk::i_perm, &xdy}, {+1.0, Pk::i_perm, &ydx}, {0.5, S3, &U}});
}

/** @brief Representatives with J_z = +1/2 for every pair: out_a = U_a c_a + (T U_a) d_a, (c_a, d_a) the eigenvector of +lambda of M_a.
 *
 * @param[in] U the representatives (compressed trees); they are left unchanged
 * @param[out] info optional: <J_z> before and after (for the sidecar of the saved wavefunctions)
 */
template <class Pk = hestenes::HestenesPacking> std::vector<std::unique_ptr<BTree>> fix_kramers_gauge(double prec, DerivativeOperator<3> &D, const std::vector<BTree *> &U, std::vector<GaugeInfo> *info = nullptr) {
    const int N = static_cast<int>(U.size());
    Eigen::MatrixXcd C = Eigen::MatrixXcd::Zero(2 * N, N);
    if (info != nullptr) info->assign(N, GaugeInfo());
    for (int a = 0; a < N; a++) {
        BTree JzU(U[a]->getMRA());
        apply_Jz<Pk>(prec, JzU, D, *U[a]);
        const ZW r = hdot<Pk>(*U[a], JzU); // z = <U|Jz U>, w = <T U|Jz U>
        Eigen::Matrix2cd Mx;
        Mx << r.z.real(), std::conj(r.w), r.w, -r.z.real();
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix2cd> es(Mx);
        Eigen::Vector2cd v = es.eigenvectors().col(1); // eigenvalues ascending: column 1 is +lambda
        const std::complex<double> lead = std::abs(v(0)) > 1.0e-6 ? v(0) : v(1);
        v *= std::conj(lead) / std::abs(lead); // fix the leftover phase: the first non-negligible coefficient is real and positive
        C(2 * a, a) = v(0);
        C(2 * a + 1, a) = v(1);
        if (info != nullptr) {
            (*info)[a].jz_before = r.z.real();
            (*info)[a].jz_after = es.eigenvalues()(1);
            (*info)[a].offdiag = std::abs(r.w);
        }
    }
    std::vector<std::unique_ptr<BTree>> out;
    rotate_representatives<Pk>(prec, U, C, out);
    return out;
}

} // namespace mv
} // namespace mrcpp
