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
#include "catch2/catch_all.hpp"

#include "hestenes_fixtures.h"
#include "mv/KramersLinAlg.h"
#include "mv/biquat.h"

#include <random>

using namespace mv_test;
namespace hs = mrcpp::mv::biquat;
using Pk = mrcpp::mv::biquat::BiquatPacking;
using hs_fix::RandSpinor;
using hs_fix::make_mra;
using hs_fix::prec;

namespace mv_biquat_kramers {

using Tree = FunctionTree<3, BQ>;
using Mat = Eigen::MatrixXcd;

static std::unique_ptr<Tree> project_spin(MultiResolutionAnalysis<3> &mra, const RandSpinor &s) {
    auto t = std::make_unique<Tree>(mra);
    AnalyticFunction<3, BQ> f(s);
    project<3, BQ>(prec, *t, f);
    return t;
}
static double max_dev(const Mat &A, const Mat &B) { return (A - B).cwiseAbs().maxCoeff(); }

TEST_CASE("Expanded Gram matrix equals the 4c Gram matrix of (U, TU) and Loewdin orthonormalises both conditions", "[mv_biquat_kramers], [biquat_lowdin]") {
    std::unique_ptr<MultiResolutionAnalysis<3>> mra(make_mra());
    // two non-orthogonal pairs, then mixed with a non-real quaternion matrix (rotation of the Kramers-pair space)
    auto U1 = project_spin(*mra, RandSpinor(31)), U2 = project_spin(*mra, RandSpinor(32));
    std::vector<Tree *> U = {U1.get(), U2.get()};
    Tree TU1(*mra), TU2(*mra);
    perm_tree(*U1, TU1, hs::T_perm);
    perm_tree(*U2, TU2, hs::T_perm);
    std::vector<Tree *> V = {U1.get(), &TU1, U2.get(), &TU2};

    const Mat G = mv::expanded_matrix<Pk>(U, U);
    REQUIRE(max_dev(G, G.adjoint()) < 1e-10);
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) REQUIRE(std::abs(G(i, j) - mv::hdot<Pk>(*V[i], *V[j]).z) < 1e-10);

    SECTION("Loewdin") {
        double smallest = 0.0;
        const Mat C = mv::lowdin_columns<Pk>(U, &smallest);
        REQUIRE(smallest > 1e-3);
        std::vector<std::unique_ptr<Tree>> N;
        mv::rotate_representatives<Pk>(prec * 0.1, U, C, N);
        std::vector<Tree *> Np = {N[0].get(), N[1].get()};
        const Mat Gn = mv::expanded_matrix<Pk>(Np, Np);
        REQUIRE(max_dev(Gn, Mat::Identity(4, 4)) < 20 * prec);
        // the second column of every pair is the partner T v of the first (coefficient structure)
        for (int j = 0; j < 2; j++) {
            const Mat R = mv::inverse_sqrt(G);
            REQUIRE((mv::T_on_coefficients(R.col(2 * j)) - R.col(2 * j + 1)).norm() < 1e-9);
        }
    }
    SECTION("real-part-only Gram-Schmidt (the old driver rule) leaves the restricted conditions violated") {
        const double s = mv::hdot<Pk>(*U1, *U2).z.real() / mv::hdot<Pk>(*U1, *U1).z.real();
        Tree t(*mra);
        mv::perm_add<BQ>(prec * 0.1, t, {{1.0, hs::id_perm, U2.get()}, {-s, hs::id_perm, U1.get()}});
        std::vector<Tree *> A = {U1.get(), &t};
        const Mat Ga = mv::expanded_matrix<Pk>(A, A);
        // Im z_12 and w_12 are not removed
        const double left = std::abs(Ga(0, 2)) + std::abs(Ga(1, 2));
        REQUIRE(left > 1e-3);
    }
}

TEST_CASE("Canonicalisation of a T-symmetric Hermitian matrix", "[mv_biquat_kramers], [biquat_canon]") {
    std::mt19937 rng(77);
    std::normal_distribution<double> d(0.0, 1.0);
    const int N = 3;
    // blocks: Hermitian Z, antisymmetric W  (z_ba = z_ab*, w_ba = -w_ab, as for a T-symmetric operator)
    Mat Z(N, N), W(N, N);
    for (int a = 0; a < N; a++)
        for (int b = 0; b <= a; b++) {
            const std::complex<double> z(d(rng), a == b ? 0.0 : d(rng)), w(d(rng), d(rng));
            Z(a, b) = z; Z(b, a) = std::conj(z);
            W(a, b) = a == b ? 0.0 : w; W(b, a) = a == b ? 0.0 : -w;
        }
    const Mat F = mv::expand_blocks(Z, W);
    REQUIRE(max_dev(F, F.adjoint()) < 1e-12);
    const mv::Canonical can = mv::canonicalize(F);
    REQUIRE(can.worst_partner_residual < 1e-10);
    Mat full(2 * N, 2 * N);
    for (int j = 0; j < N; j++) {
        full.col(2 * j) = can.C.col(j);
        full.col(2 * j + 1) = mv::T_on_coefficients(can.C.col(j));
        // partner is an eigenvector with the same eigenvalue
        REQUIRE((F * full.col(2 * j + 1) - can.eps[j] * full.col(2 * j + 1)).norm() < 1e-10);
    }
    REQUIRE(max_dev(full.adjoint() * full, Mat::Identity(2 * N, 2 * N)) < 1e-10);
    // exactly degenerate input (two pairs with the same energy): still N orthonormal representatives
    Mat Zd = Mat::Identity(2, 2), Wd = Mat::Zero(2, 2);
    const mv::Canonical cd = mv::canonicalize(mv::expand_blocks(Zd, Wd));
    REQUIRE(cd.eps.size() == 2);
}

} // namespace mv_biquat_kramers
