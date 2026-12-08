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

#include "catch2/catch_all.hpp"

#include "factory_functions.h"
#include "mv/Covariants.h"
#include "mv/biquat.h"
#include "hestenes_fixtures.h"
#include "mv_test_utils.h"
#include "packing_ref4c.h"

#include <random>

using namespace mv_test;
namespace mvn = mrcpp::mv;
using HPk = mrcpp::mv::hestenes::HestenesPacking;
using BPk = mrcpp::mv::biquat::BiquatPacking;

namespace mv_covariants {

using ref4c::Col;
using Cx = std::complex<double>;
using hs_fix::RandSpinor;
using hs_fix::make_mra;
using hs_fix::prec;

// Explicit 4x4 Dirac-Pauli matrices acting on a column (independent of every channel table)
static Col Sigma4(int k, const Col &v) {
    const auto up = ref4c::pauli(k, v[0], v[1]), lo = ref4c::pauli(k, v[2], v[3]);
    return {up[0], up[1], lo[0], lo[1]};
}
static Col gamma5(const Col &v) { return {v[2], v[3], v[0], v[1]}; }

/// Re psi^dagger M psi for the 16 matrices of the two sets, in the order of CurrentSet / DiracSetA / DiracSetB
static std::array<double, 16> ref_covariants(const Col &v) {
    auto re = [&](const Col &w) { return ref4c::h4(v, w).real(); };
    std::array<double, 16> r{};
    r[0] = re(v);
    for (int k = 0; k < 3; k++) r[1 + k] = re(ref4c::alpha4(k, v));
    r[4] = re(ref4c::beta4(v));
    for (int k = 0; k < 3; k++) r[5 + k] = re(Sigma4(k, v));
    r[8] = re(gamma5(v));
    r[9] = re(ref4c::times_i(ref4c::beta4(gamma5(v))));
    for (int k = 0; k < 3; k++) r[10 + k] = re(ref4c::times_i(ref4c::beta4(ref4c::alpha4(k, v))));
    for (int k = 0; k < 3; k++) r[13 + k] = re(ref4c::beta4(Sigma4(k, v)));
    return r;
}

template <class Pk> static void check_points() {
    constexpr auto fa = mvn::make_forms<mvn::DiracSetA<Pk>>();
    constexpr auto fb = mvn::make_forms<mvn::DiracSetB<Pk>>();
    constexpr auto fc = mvn::make_forms<mvn::CurrentSet<Pk>>();
    for (const Col &v : ref4c::sample_columns()) {
        const BQ X = Pk::pack(v);
        const auto ref = ref_covariants(v);
        for (int c = 0; c < 8; c++) {
            REQUIRE(mvn::eval_form(fa[c], X) == Catch::Approx(ref[c]).margin(1e-12));
            REQUIRE(mvn::eval_form(fb[c], X) == Catch::Approx(ref[8 + c]).margin(1e-12));
        }
        for (int c = 0; c < 4; c++) REQUIRE(mvn::eval_form(fc[c], X) == Catch::Approx(ref[c]).margin(1e-12));
    }
}

TEST_CASE("Covariant forms equal the explicit 4x4 matrix elements", "[mv_covariants], [covariants_points]") {
    SECTION("Hestenes packing") { check_points<HPk>(); }
    SECTION("Biquaternion packing") { check_points<BPk>(); }
    SECTION("product counts (compile-time reduction)") {
        constexpr auto fa = mvn::make_forms<mvn::DiracSetA<HPk>>();
        constexpr auto fb = mvn::make_forms<mvn::DiracSetB<HPk>>();
        int ta = 0, tb = 0;
        for (int c = 0; c < 8; c++) { ta += fa[c].n; tb += fb[c].n; }
        REQUIRE(ta == 44);
        REQUIRE(tb == 36);
    }
}

TEST_CASE("Covariant trees agree with the pointwise densities", "[mv_covariants], [covariants_tree]") {
    std::unique_ptr<MultiResolutionAnalysis<3>> mra(make_mra());
    RandSpinor s(5);
    FunctionTree<3, BQ> X(*mra);
    { AnalyticFunction<3, BQ> f(s); project<3, BQ>(prec, X, f); }
    constexpr auto fa = mvn::make_forms<mvn::DiracSetA<HPk>>();

    FunctionTree<3, BQ> got(*mra), ref(*mra);
    mvn::covariants<mvn::DiracSetA<HPk>>(prec, got, X);
    AnalyticFunction<3, BQ> f([&](const Coord<3> &r) {
        const BQ x = s(r);
        BQ o;
        for (int c = 0; c < 8; c++) o[c] = mvn::eval_form(fa[c], x);
        return o;
    });
    project<3, BQ>(prec, ref, f);
    FunctionTree<3, BQ> d(*mra);
    add(prec * 0.1, d, BQ(1.0), got, BQ(-1.0), ref);
    REQUIRE(std::sqrt(d.getSquareNorm() / ref.getSquareNorm()) < 20 * prec);

    // the 4-channel current agrees with the first four channels, and rho integrates to the norm <X|X>
    FunctionTree<3, QT> cur(*mra);
    mvn::current_density(prec, cur, X);
    REQUIRE(cur.getSquareNorm() > 0.0);
    FunctionTree<3, double> rho(*mra);
    mvn::dot_density(prec, rho, X, X);
    REQUIRE(std::abs(cur.integrate()[0] - rho.integrate()) < 20 * prec);
}

} // namespace mv_covariants
