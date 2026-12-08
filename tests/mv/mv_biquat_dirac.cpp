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
#include "mv/DiracCalculator.h"
#include "mv/KramersLinAlg.h"
#include "mv/biquat.h"

using namespace mv_test;
namespace hs = mrcpp::mv::biquat;
namespace hh = mrcpp::mv::hestenes;
using Pk = mrcpp::mv::biquat::BiquatPacking;
using hs_fix::RandSpinor;
using hs_fix::make_mra;
using hs_fix::prec;

namespace mv_biquat_dirac {

using Tree = FunctionTree<3, BQ>;

// X(r) and its three derivatives for the Gaussian-channel spinor (analytic)
static BQ dspin(const RandSpinor &s, int k, const Coord<3> &r) {
    BQ x = s(r);
    for (int ch = 0; ch < 8; ch++) x[ch] *= -2.0 * s.a[ch] * (r[k] - s.ctr[ch][k]);
    return x;
}
// D0 X + shift X, pointwise: M beta(X) + shift X - c sum_k alpha_k (d_k X) J
static BQ dirac_point(const RandSpinor &s, const Coord<3> &r, double M, double c, double shift) {
    BQ out = hh::apply_perm(hs::beta_perm, s(r)) * M + s(r) * shift;
    for (int k = 0; k < 3; k++) out -= hh::apply_perm(hs::alpha_perm[k], hh::apply_perm(hs::i_perm, dspin(s, k, r))) * c;
    return out;
}


// Unfused reference: (h0 + shift) g = M beta(g) + shift g - c sum_k alpha_k (i d_k g), with the three derivative trees and one perm_add (biquaternion tables)
static void apply_h0_plus_pk(double prec, Tree &out, Tree &g, ABGVOperator<3> &D, double M, double c, double shift) {
    std::array<std::unique_ptr<Tree>, 3> dg;
    for (int k = 0; k < 3; k++) {
        dg[k] = std::make_unique<Tree>(g.getMRA());
        apply(*dg[k], D, g, k);
    }
    std::vector<mv::PermTerm<BQ>> terms = {{M, Pk::beta_perm, &g}, {shift, Pk::id_perm, &g}};
    for (int k = 0; k < 3; k++) terms.push_back({-c, mv::compose(Pk::alpha_perm[k], Pk::i_perm), dg[k].get()});
    mv::perm_add<BQ>(prec, out, terms);
}

TEST_CASE("Fused Dirac operator agrees with the pointwise formula and with the unfused version", "[mv_biquat_dirac], [biquat_dirac]") {
    std::unique_ptr<MultiResolutionAnalysis<3>> mra(make_mra());
    const double c = c_light, M = c * c, shift = 0.37 * M;
    RandSpinor s(41);
    Tree X(*mra), ref(*mra), fused(*mra), unfused(*mra), scaled(*mra);
    { AnalyticFunction<3, BQ> f(s); project<3, BQ>(prec, X, f); }
    { AnalyticFunction<3, BQ> f([&](const Coord<3> &r) { return dirac_point(s, r, M, c, shift); }); project<3, BQ>(prec, ref, f); }
    ABGVOperator<3> D(*mra, 0.0, 0.0);

    mv::apply_dirac<Pk>(fused, D, X, M, shift, c);
    apply_h0_plus_pk(prec, unfused, X, D, M, c, shift);
    const double nref = std::sqrt(ref.getSquareNorm());
    Tree d1(*mra), d2(*mra);
    add(prec * 0.1, d1, BQ(1.0), fused, BQ(-1.0), ref);
    add(prec * 0.1, d2, BQ(1.0), fused, BQ(-1.0), unfused);
    // the derivative has no precision control: compare against the size of the leading (mass) term
    INFO("fused-pointwise " << std::sqrt(d1.getSquareNorm()) / nref << "  fused-unfused " << std::sqrt(d2.getSquareNorm()) / nref);
    REQUIRE(std::sqrt(d1.getSquareNorm()) / nref < 50 * prec);
    REQUIRE(std::sqrt(d2.getSquareNorm()) / nref < 50 * prec);

    // the scalar a multiplies everything
    mv::apply_dirac<Pk>(scaled, D, X, M, shift, c, -0.25);
    Tree d3(*mra);
    add(prec * 0.1, d3, BQ(1.0), scaled, BQ(0.25), fused);
    REQUIRE(std::sqrt(d3.getSquareNorm()) / nref < 1e-9);

    // negative control: the opposite kinetic sign must be visible
    Tree bad(*mra), d4(*mra);
    mv::apply_dirac<Pk>(bad, D, X, M, shift, -c);
    add(prec * 0.1, d4, BQ(1.0), bad, BQ(-1.0), ref);
    REQUIRE(std::sqrt(d4.getSquareNorm()) / nref > 1e-3);

    // negative control: the Hestenes tables on biquaternion data are not the Dirac operator of this packing
    Tree wrong(*mra), d5(*mra);
    mv::apply_dirac<hh::HestenesPacking>(wrong, D, X, M, shift, c);
    add(prec * 0.1, d5, BQ(1.0), wrong, BQ(-1.0), ref);
    REQUIRE(std::sqrt(d5.getSquareNorm()) / nref > 1e-3);
}

TEST_CASE("Dirac operator is Hermitian", "[mv_biquat_dirac], [biquat_dirac_herm]") {
    std::unique_ptr<MultiResolutionAnalysis<3>> mra(make_mra());
    const double c = c_light, M = c * c;
    RandSpinor s1(51), s2(52);
    Tree X(*mra), Y(*mra), DX(*mra), DY(*mra);
    { AnalyticFunction<3, BQ> f(s1); project<3, BQ>(prec, X, f); }
    { AnalyticFunction<3, BQ> f(s2); project<3, BQ>(prec, Y, f); }
    ABGVOperator<3> D(*mra, 0.0, 0.0);
    mv::apply_dirac<Pk>(DX, D, X, M, 0.0, c);
    mv::apply_dirac<Pk>(DY, D, Y, M, 0.0, c);
    const mv::ZW a = mv::hdot<Pk>(Y, DX), b = mv::hdot<Pk>(X, DY); // <Y|D X> and <X|D Y>
    REQUIRE(std::abs(a.z - std::conj(b.z)) < 50 * prec * M);
}

} // namespace mv_biquat_dirac
