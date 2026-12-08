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

namespace mv_symmetry {

// smooth 8-channel (or 4-channel) test spinor: polynomial times Gaussian, different per channel
static double chan(int i, const Coord<3> &r) {
    double x = r[0], y = r[1], z = r[2];
    double g = std::exp(-(x * x + y * y + z * z));
    switch (i % 4) {
        case 0: return (1.0 + 0.3 * x) * g;
        case 1: return (0.5 * y - 0.2 * z) * g;
        case 2: return (z + 0.1 * x * y) * g;
        default: return (0.7 - 0.4 * x * z) * g;
    }
}
template <class T> static T spinor(const Coord<3> &r) {
    T m;
    for (int i = 0; i < T::N; i++) m[i] = (1.0 + 0.1 * i) * chan(i + 1, r);
    return m;
}

TEST_CASE("Time reversal, charge conjugation as signed permutations (1bq)", "[mv_symmetry]") {
    using Alg = mv::Even13;
    constexpr auto Tp = mv::sandwich<Alg>(0b0001, 0b1011); // T x = g0 x g0 g1 g3
    constexpr auto Cp = mv::right_mult<Alg>(0b0011);        // C x = x g01
    constexpr auto Bp = mv::right_mult<Alg>(0b0110, -1);    // x B, the complex unit
    const double prec = 1.0e-5, c = c_light, M = c * c;

    SECTION("table identities (exact integers)") {
        auto TT = mv::compose(Tp, Tp);
        auto CC = mv::compose(Cp, Cp);
        auto TB = mv::compose(Bp, Tp), BT = mv::compose(Tp, Bp);
        for (int i = 0; i < BQ::N; i++) {
            REQUIRE(TT.idx[i] == i);
            REQUIRE(TT.sign[i] == -1);                 // T^2 = -1
            REQUIRE(CC.idx[i] == i);
            REQUIRE(CC.sign[i] == +1);                 // C^2 = +1 for the right g01 multiplication (g01^2 = +1)
            REQUIRE(TB.idx[i] == BT.idx[i]);
            REQUIRE(TB.sign[i] == -BT.sign[i]);        // T(Psi B) = -(T Psi) B: antilinear
        }
    }

    BoundingBox<3> box(-2, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(7);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    ABGVOperator<3> D(mra, 0.0, 0.0);
    FunctionTree<3, BQ> psi(mra), tpsi(mra), ttpsi(mra), cpsi(mra);
    { AnalyticFunction<3, BQ> f([](const Coord<3> &r) { return spinor<BQ>(r); }); project<3, BQ>(prec, psi, f); }
    FunctionTree<3, double> V(mra), mV(mra);
    project<3, double>(prec, V, [](const Coord<3> &r) { return -2.0 * std::exp(-(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])); });
    copy_grid(mV, V);
    copy_func(mV, V);
    mV.rescale(-1.0);
    perm_tree(psi, tpsi, Tp);
    perm_tree(tpsi, ttpsi, Tp);
    perm_tree(psi, cpsi, Cp);
    const double n2 = psi.getSquareNorm();

    SECTION("T T Psi = - Psi, and T preserves the norm") {
        FunctionTree<3, BQ> d(mra);
        lincomb<BQ>(prec, d, {{1.0, &ttpsi}, {1.0, &psi}});
        REQUIRE(d.getSquareNorm() <= 1.0e-28 * n2);
        REQUIRE(tpsi.getSquareNorm() == Catch::Approx(n2).epsilon(1.0e-14));
    }

    SECTION("Kramers self pair: P_B((T Psi)^dagger Psi) vanishes pointwise") {
        FunctionTree<3, BQ> td(mra), X(mra);
        perm_tree(tpsi, td, conj_perm<BQ>());
        multiply<3, BQ>(prec, X, BQ(1.0), td, psi);
        // P_B keeps the scalar channel 0 and the g12 channel 4 (the complex plane span{1,B})
        REQUIRE(channel_sq<BQ>(X, {0, 4}) <= 1.0e-26 * n2 * n2);
        // the other channels are not small: the test can fail
        REQUIRE(channel_sq<BQ>(X, {1, 2, 3, 5, 6, 7}) > 1.0e-6 * n2 * n2);
    }

    SECTION("Rayleigh quotient is T-invariant; C flips the spectrum with V -> -V") {
        const double e_psi = energy_numer(prec, psi, V, D, M, c);
        const double e_tpsi = energy_numer(prec, tpsi, V, D, M, c);
        REQUIRE(std::abs(e_tpsi - e_psi) <= 1.0e-9);
        const double e_c = energy_numer(prec, cpsi, mV, D, M, c); // <C psi|(h0 - V)|C psi>
        REQUIRE(std::abs(e_c + e_psi) <= 1.0e-9);                  // = -<psi|(h0 + V)|psi>
        // h0 anticommutes with C: h0 (C psi) + C (h0 psi) = 0
        FunctionTree<3, BQ> h_cpsi(mra), h_psi(mra), c_hpsi(mra), r(mra);
        apply_h0_plus(prec, h_cpsi, cpsi, D, M, c, 0.0);
        apply_h0_plus(prec, h_psi, psi, D, M, c, 0.0);
        perm_tree(h_psi, c_hpsi, Cp);
        lincomb<BQ>(prec, r, {{1.0, &h_cpsi}, {1.0, &c_hpsi}});
        REQUIRE(std::sqrt(r.getSquareNorm()) <= 1.0e-9 * M * std::sqrt(n2));
    }
}

TEST_CASE("Time reversal is right multiplication by j in the Pauli (2q) layout", "[mv_symmetry]") {
    using Alg = mv::Even30;
    constexpr auto Tq = mv::right_mult<Alg>(0b101, -1); // j = -e13
    constexpr auto Iq = mv::right_mult<Alg>(0b110);     // right multiplication by e23 = i, the complex unit
    const double prec = 1.0e-5;
    for (int i = 0; i < QT::N; i++) {
        auto TT = mv::compose(Tq, Tq);
        REQUIRE(TT.idx[i] == i);
        REQUIRE(TT.sign[i] == -1);
        auto TI = mv::compose(Iq, Tq), IT = mv::compose(Tq, Iq);
        REQUIRE(TI.idx[i] == IT.idx[i]);
        REQUIRE(TI.sign[i] == -IT.sign[i]); // antilinear with respect to right i
    }
    BoundingBox<3> box(-2, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(7);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    FunctionTree<3, QT> q(mra), tq(mra), td(mra), X(mra);
    { AnalyticFunction<3, QT> f([](const Coord<3> &r) { return spinor<QT>(r); }); project<3, QT>(prec, q, f); }
    perm_tree(q, tq, Tq);
    perm_tree(tq, td, conj_perm<QT>());
    multiply<3, QT>(prec, X, QT(1.0), td, q);
    const double n2 = q.getSquareNorm();
    // (q j)^dagger q = -j |q|^2 : pure j, so the complex part span{1, i} (channels 0 and 3) is zero
    REQUIRE(channel_sq<QT>(X, {0, 3}) <= 1.0e-26 * n2 * n2);
    REQUIRE(channel_sq<QT>(X, {2}) > 1.0e-6 * n2 * n2);
}

} // namespace mv_symmetry
