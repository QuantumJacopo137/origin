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

namespace mv_current {

// One geometric product gives rho and the whole 4-current: Psi Psi^dagger = rho + sum_k (j_k/c) g0k (verified channels 0, 1, 2, 3).
// Psi Psi~ = rho_s + rho_p I.  Reference: point-nucleus Dirac 1s, <beta> = gamma, L = int (x j_y - y j_x) = (1 + 2 gamma)/3.
static void run(double Z, double prec, bool strict_L) {
    BoundingBox<3> box(-2, {-1, -1, -1}, {2, 2, 2}); // [-4,4]^3 holds e^{-Zr} for Z >= 10
    InterpolatingBasis basis(7);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    const double c = c_light;
    Dirac1s ref(Z, c);

    FunctionTree<3, BQ> psi(mra), pd(mra), pt(mra), rho(mra), sc(mra);
    { AnalyticFunction<3, BQ> f(ref); project<3, BQ>(prec, psi, f); }
    const double n2 = psi.getSquareNorm();
    REQUIRE(n2 == Catch::Approx(1.0).margin(20 * prec));

    perm_tree(psi, pd, conj_perm<BQ>());
    perm_tree(psi, pt, rev_perm<BQ>());
    multiply<3, BQ>(prec, rho, BQ(1.0), psi, pd); // Psi Psi^dagger
    multiply<3, BQ>(prec, sc, BQ(1.0), psi, pt);  // Psi Psi~

    // density and current
    BQ tot = rho.integrate();
    REQUIRE(tot[0] == Catch::Approx(n2).margin(20 * prec));                 // int rho = norm
    for (int k = 1; k <= 3; k++) REQUIRE(std::abs(c * tot[k]) <= 20 * prec * c); // int j = 0 (stationary state), scale c rho
    // <beta> = int (Psi Psi~)_0 = gamma
    BQ bs = sc.integrate();
    REQUIRE(bs[0] / n2 == Catch::Approx(ref.beta_expect()).margin(20 * prec));
    REQUIRE(std::abs(bs[7]) <= 20 * prec); // pseudoscalar density integrates to zero for a state of definite parity

    // magnetic number L = c int (x j_y/c - y j_x/c): j_x = c rho[1], j_y = c rho[2] (g01, g02 channels)
    FunctionTree<3, double> X(mra), Y(mra);
    project<3, double>(prec, X, [](const Coord<3> &r) { return r[0]; });
    project<3, double>(prec, Y, [](const Coord<3> &r) { return r[1]; });
    FunctionTree<3, BQ> xr(mra), yr(mra);
    multiply_real(prec, xr, X, rho);
    multiply_real(prec, yr, Y, rho);
    const double L = c * (xr.integrate()[2] - yr.integrate()[1]) / n2;
    WARN("S2 Z=" << Z << " prec=" << prec << "  L=" << L << " ref=" << ref.L_expect() << " dL=" << L - ref.L_expect() << "  beta=" << bs[0] / n2 << " ref=" << ref.beta_expect() << " dbeta=" << bs[0] / n2 - ref.beta_expect());
    REQUIRE(L == Catch::Approx(ref.L_expect()).margin(strict_L ? 20 * prec : 100 * prec)); // sign + : a minus sign = convention bug
    if (Z >= 10) REQUIRE(std::abs(L - 1.0) > 0.4 * (1.0 - ref.L_expect()));         // the non-relativistic value 1 must be excluded

    // Fierz identity at sample points: rho^2 - |j/c|^2 = rho_s^2 + rho_p^2, from two product trees
    for (Coord<3> p : {Coord<3>{0.05, -0.03, 0.02}, Coord<3>{-0.1, 0.07, 0.15}, Coord<3>{0.2, 0.1, -0.05}}) {
        BQ a = rho.evalf(p), b = sc.evalf(p);
        double lhs = a[0] * a[0] - a[1] * a[1] - a[2] * a[2] - a[3] * a[3];
        double rhs = b[0] * b[0] + b[7] * b[7];
        INFO("Fierz at a point: " << lhs << " vs " << rhs);
        REQUIRE(lhs == Catch::Approx(rhs).epsilon(1.0e-3));
    }
}

TEST_CASE("Current density and Breit magnetic moment from one product (1bq), Z = 10", "[mv_current]") { run(10.0, 1.0e-5, false); }
TEST_CASE("Current density and Breit magnetic moment from one product (1bq), Z = 20", "[mv_current]") { run(20.0, 1.0e-5, false); }

} // namespace mv_current
