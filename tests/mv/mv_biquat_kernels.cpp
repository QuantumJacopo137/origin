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
#include "mv/ChannelCalculators.h"
#include "mv/DensityCalculators.h"
#include "mv/biquat.h"
#include "hestenes_fixtures.h"
#include "mv_test_utils.h"

#include <random>

using namespace mv_test;
namespace hs = mrcpp::mv::biquat;
using Pk = mrcpp::mv::biquat::BiquatPacking;

namespace mv_biquat_kernels {

using hs_fix::RandSpinor;
using hs_fix::make_mra;
using hs_fix::prec;

using Tree = FunctionTree<3, BQ>;
using QTree = FunctionTree<3, QT>;
using RTree = FunctionTree<3, double>;

template <class T> static double rel_diff(FunctionTree<3, T> &a, FunctionTree<3, T> &b) {
    FunctionTree<3, T> d(a.getMRA());
    add(prec * 0.1, d, T(1.0), a, T(-1.0), b);
    return std::sqrt(d.getSquareNorm() / b.getSquareNorm());
}

TEST_CASE("perm_add equals perm_tree + lincomb", "[mv_biquat_kernels], [biquat_permadd]") {
    std::unique_ptr<MultiResolutionAnalysis<3>> mra(make_mra());
    RandSpinor s1(1), s2(2);
    Tree X(*mra), Y(*mra);
    { AnalyticFunction<3, BQ> f(s1); project<3, BQ>(prec, X, f); }
    { AnalyticFunction<3, BQ> f(s2); project<3, BQ>(prec, Y, f); }

    Tree ref(*mra), got(*mra), pa(*mra), pb(*mra);
    perm_tree(X, pa, hs::T_perm);
    perm_tree(Y, pb, hs::TJ_perm);
    lincomb(prec * 0.1, ref, {{0.7, &pa}, {-1.3, &pb}, {0.4, &X}});
    mv::perm_add<BQ>(prec * 0.1, got, {{0.7, hs::T_perm, &X}, {-1.3, hs::TJ_perm, &Y}, {0.4, hs::id_perm, &X}});
    REQUIRE(rel_diff(got, ref) < 1e-9);
    // negative control: a wrong permutation must be seen
    Tree bad(*mra);
    mv::perm_add<BQ>(prec * 0.1, bad, {{0.7, hs::T_perm, &X}, {-1.3, hs::i_perm, &Y}, {0.4, hs::id_perm, &X}});
    REQUIRE(rel_diff(bad, ref) > 1e-2);
}

TEST_CASE("Spinor bilinear calculators agree with the pointwise formulas", "[mv_biquat_kernels], [biquat_bilinear]") {
    std::unique_ptr<MultiResolutionAnalysis<3>> mra(make_mra());
    RandSpinor s1(3), s2(4);
    Tree X(*mra), Y(*mra);
    { AnalyticFunction<3, BQ> f(s1); project<3, BQ>(prec, X, f); }
    { AnalyticFunction<3, BQ> f(s2); project<3, BQ>(prec, Y, f); }

    SECTION("dot density") {
        RTree got(*mra), ref(*mra);
        mv::dot_density(prec, got, X, Y);
        AnalyticFunction<3, double> f([&](const Coord<3> &r) { return hs::g(s1(r), s2(r)); });
        project<3, double>(prec, ref, f);
        REQUIRE(rel_diff(got, ref) < 20 * prec);
        // the integral of the density is the scalar part of <X|Y>
        REQUIRE(std::abs(dot(X, Y)[0] - got.integrate()) < 20 * prec);
    }
    SECTION("pair density") {
        QTree got(*mra), ref(*mra);
        mv::pair_density<Pk>(prec, got, X, Y);
        AnalyticFunction<3, QT> f([&](const Coord<3> &r) { return hs::pair_density(s1(r), s2(r)); });
        project<3, QT>(prec, ref, f);
        REQUIRE(rel_diff(got, ref) < 20 * prec);
        // negative control: the Hestenes pair density of biquaternion data is a different field
        QTree wrong(*mra);
        mv::pair_density(prec, wrong, X, Y);
        REQUIRE(rel_diff(wrong, ref) > 1e-2);
    }
    SECTION("module product, with and without conjugated density") {
        QTree k(*mra);
        AnalyticFunction<3, QT> fk([&](const Coord<3> &r) { return hs::pair_density(s2(r), s1(r)); });
        project<3, QT>(prec, k, fk);
        for (bool cj : {false, true}) {
            Tree got(*mra), ref(*mra);
            mv::module_product<Pk>(prec, got, X, k, cj);
            AnalyticFunction<3, BQ> f([&](const Coord<3> &r) { return hs::module_product(s1(r), hs::pair_density(s2(r), s1(r)), cj); });
            project<3, BQ>(prec, ref, f);
            REQUIRE(rel_diff(got, ref) < 20 * prec);
        }
    }
}

} // namespace mv_biquat_kernels
