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

#include "factory_functions.h"
#include "mv_test_utils.h"

using namespace mv_test;

namespace mv_rotor {

using Tree = FunctionTree<3, BQ>;
using RTree = FunctionTree<3, double>;

// magnetic vector  L = int r x j,  j_k = c (Psi Psi^dagger)_{g0k}
static std::array<double, 3> L_vector(double prec, Tree &psi, double c) {
    auto &mra = psi.getMRA();
    Tree pd(mra), rho(mra);
    perm_tree(psi, pd, conj_perm<BQ>());
    multiply<3, BQ>(prec, rho, BQ(1.0), psi, pd);
    const double n2 = psi.getSquareNorm();
    RTree X[3] = {RTree(mra), RTree(mra), RTree(mra)};
    for (int a = 0; a < 3; a++) project<3, double>(prec, X[a], [a](const Coord<3> &r) { return r[a]; });
    double I[3][3]; // I[a][b] = int x_a j_b / c
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) {
            Tree t(mra);
            multiply_real(prec, t, X[a], rho);
            I[a][b] = t.integrate()[1 + b];
        }
    return {c * (I[1][2] - I[2][1]) / n2, c * (I[2][0] - I[0][2]) / n2, c * (I[0][1] - I[1][0]) / n2};
}

TEST_CASE("Rotor covariance: Psi -> R Psi(R^-1 x) with R = exp(-I sigma_y theta/2) turns the current moment", "[mv_rotor]") {
    const double prec = 1.0e-5, c = c_light, Z = 10.0, th = M_PI / 2.0;
    BoundingBox<3> box(-2, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(7);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    Dirac1s ref(Z, c);
    // R = cos(th/2) - sin(th/2) I sigma_y, I sigma_y = +g13 (channel 5)
    BQ R, Rt;
    R[0] = std::cos(th / 2); R[5] = -std::sin(th / 2);
    Rt = R; Rt[5] = -R[5]; // reversion
    auto rot_inv = [&](const Coord<3> &p) { // R_y(-th) p
        return Coord<3>{p[0] * std::cos(th) - p[2] * std::sin(th), p[1], p[0] * std::sin(th) + p[2] * std::cos(th)};
    };
    Tree psi(mra), psi2(mra);
    { AnalyticFunction<3, BQ> f(ref); project<3, BQ>(prec, psi, f); }
    { AnalyticFunction<3, BQ> f([&](const Coord<3> &p) { return R * ref(rot_inv(p)); }); project<3, BQ>(prec, psi2, f); }
    REQUIRE(psi2.getSquareNorm() == Catch::Approx(psi.getSquareNorm()).epsilon(1.0e-4));

    auto L0 = L_vector(prec, psi, c), L1 = L_vector(prec, psi2, c);
    WARN("S7 L before = (" << L0[0] << ", " << L0[1] << ", " << L0[2] << ")   after rotation by pi/2 about y = (" << L1[0] << ", " << L1[1] << ", " << L1[2] << ")   reference (" << ref.L_expect() << ", 0, 0)");
    REQUIRE(L0[2] == Catch::Approx(ref.L_expect()).margin(1.0e-4));
    REQUIRE(std::abs(L0[0]) + std::abs(L0[1]) < 1.0e-4);
    REQUIRE(L1[0] == Catch::Approx(ref.L_expect()).margin(1.0e-4)); // z -> +x, by the same R that rotated the coordinates
    REQUIRE(std::abs(L1[1]) + std::abs(L1[2]) < 1.0e-4);

    // every bilinear transforms as X -> R X(R^-1 x) R~ : check the product tree of the rotated spinor against that rule
    Tree pd(mra), rho(mra), pd2(mra), rho2(mra);
    perm_tree(psi, pd, conj_perm<BQ>());
    multiply<3, BQ>(prec, rho, BQ(1.0), psi, pd);
    perm_tree(psi2, pd2, conj_perm<BQ>());
    multiply<3, BQ>(prec, rho2, BQ(1.0), psi2, pd2);
    for (Coord<3> p : {Coord<3>{0.05, -0.03, 0.02}, Coord<3>{-0.1, 0.07, 0.15}, Coord<3>{0.2, 0.1, -0.05}}) {
        BQ got = rho2.evalf(p);
        BQ want = R * rho.evalf(rot_inv(p)) * Rt;
        for (int i = 0; i < 8; i++) REQUIRE(got[i] == Catch::Approx(want[i]).margin(1.0e-3 * (1.0 + std::abs(want[0]))));
    }
}

} // namespace mv_rotor
