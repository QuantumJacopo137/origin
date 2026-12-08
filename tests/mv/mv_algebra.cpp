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

#include "mv/algebra.h"

#include <Eigen/Dense>
#include <complex>

using namespace mrcpp::mv;

namespace mv_algebra {

using Mat = Eigen::Matrix<std::complex<double>, 4, 4>;

// Explicit Dirac-representation gamma matrices (upper index), metric (+,-,-,-): gamma_0^2 = +1, gamma_k^2 = -1
static Mat gamma_matrix(int mu) {
    using C = std::complex<double>;
    Eigen::Matrix2cd s[3];
    s[0] << 0, 1, 1, 0;
    s[1] << 0, C(0, -1), C(0, 1), 0;
    s[2] << 1, 0, 0, -1;
    Mat g = Mat::Zero();
    if (mu == 0) {
        g.topLeftCorner<2, 2>() = Eigen::Matrix2cd::Identity();
        g.bottomRightCorner<2, 2>() = -Eigen::Matrix2cd::Identity();
    } else {
        g.topRightCorner<2, 2>() = s[mu - 1];
        g.bottomLeftCorner<2, 2>() = -s[mu - 1];
    }
    return g;
}

// Matrix of a blade (bitmask): ordered product of gamma_i for the set bits, increasing i
static Mat blade_matrix(unsigned mask) {
    Mat m = Mat::Identity();
    for (int i = 0; i < 4; i++) {
        if ((mask >> i) & 1u) m = m * gamma_matrix(i);
    }
    return m;
}

TEST_CASE("Blade products against explicit gamma matrices", "[mv_algebra]") {
    SECTION("all 16 x 16 products of Cl(1,3)") {
        for (unsigned a = 0; a < 16; a++) {
            for (unsigned b = 0; b < 16; b++) {
                auto pr = blade_product(a, b, 1, 3);
                Mat lhs = blade_matrix(a) * blade_matrix(b);
                Mat rhs = double(pr.sign) * blade_matrix(pr.mask);
                REQUIRE((lhs - rhs).norm() < 1.0e-14);
            }
        }
    }
    SECTION("squares") {
        REQUIRE(blade_product(0b0001, 0b0001, 1, 3).sign == +1);
        for (unsigned g : {0b0010u, 0b0100u, 0b1000u}) REQUIRE(blade_product(g, g, 1, 3).sign == -1);
        REQUIRE(blade_product(0b1111, 0b1111, 1, 3).sign == -1); // I^2
        REQUIRE(blade_product(0b0110, 0b0110, 1, 3).sign == -1); // B^2
    }
}

TEST_CASE("Even13 closed under products and channel maps are signed permutations", "[mv_algebra]") {
    SECTION("even x even stays in Even13") {
        for (int i = 0; i < Even13::N; i++) {
            for (int j = 0; j < Even13::N; j++) {
                auto pr = blade_product(Even13::blades[i], Even13::blades[j], 1, 3);
                REQUIRE(Even13::index_of(pr.mask) >= 0);
            }
        }
    }
    SECTION("right multiplication by B squares to -1, I squares to -1") {
        constexpr auto B = right_mult<Even13>(0b0110, -1);
        constexpr auto Iright = right_mult<Even13>(0b1111, 1);
        for (int i = 0; i < Even13::N; i++) {
            int j = B.idx[i];
            REQUIRE(B.idx[j] == i);
            REQUIRE(B.sign[i] * B.sign[j] == -1);
            int m = Iright.idx[i];
            REQUIRE(Iright.sign[i] * Iright.sign[m] == -1);
        }
    }
    SECTION("gamma_0 x gamma_0: large blades +1, small blades -1") {
        constexpr auto s = sandwich<Even13>(0b0001, 0b0001);
        for (int i = 0; i < Even13::N; i++) {
            REQUIRE(s.idx[i] == i);
            bool large = (i == 0) or (i >= 4 and i <= 6); // 1, g12, g13, g23
            REQUIRE(s.sign[i] == (large ? 1 : -1));
        }
    }
    SECTION("composition matches matrix products") {
        // channel map of x -> sigma_1 x B compared with explicit matrices on blade matrices
        constexpr auto P = compose(left_mult<Even13>(0b0011), right_mult<Even13>(0b0110, -1));
        Mat sigma1 = blade_matrix(0b0011);
        Mat Bm = -blade_matrix(0b0110);
        for (int i = 0; i < Even13::N; i++) {
            Mat lhs = sigma1 * blade_matrix(Even13::blades[i]) * Bm;
            Mat rhs = double(P.sign[i]) * blade_matrix(Even13::blades[P.idx[i]]);
            REQUIRE((lhs - rhs).norm() < 1.0e-14);
        }
    }
}

} // namespace mv_algebra
