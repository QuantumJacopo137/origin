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
#include "mv/DensityCalculators.h"
#include "mv/DiracCalculator.h"
#include "mv/KramersLinAlg.h"
#include "mv/biquat.h"
#include "packing_ref4c.h"

#include <random>

using namespace mv_test;
namespace hs = mrcpp::mv::hestenes;
namespace bq = mrcpp::mv::biquat;
using hs_fix::make_mra;
using hs_fix::prec;
using PkH = mrcpp::mv::hestenes::HestenesPacking;
using PkB = mrcpp::mv::biquat::BiquatPacking;

namespace mv_packing_cross {

using Tree = FunctionTree<3, BQ>;
using QTree = FunctionTree<3, QT>;
using Mat = Eigen::MatrixXcd;
using ref4c::Col;
using Cx = std::complex<double>;

// ---- policy tables are the namespace tables (compile time) ----
constexpr bool same_perm(const mrcpp::mv::SignedPerm<8> &a, const mrcpp::mv::SignedPerm<8> &b) {
    for (int i = 0; i < 8; i++)
        if (a.idx[i] != b.idx[i] or a.sign[i] != b.sign[i]) return false;
    return true;
}
static_assert(same_perm(PkH::id_perm, hs::id_perm) and same_perm(PkH::i_perm, hs::i_perm) and same_perm(PkH::beta_perm, hs::beta_perm) and same_perm(PkH::T_perm, hs::T_perm) and same_perm(PkH::TJ_perm, hs::TJ_perm), "HestenesPacking tables must equal the hestenes:: tables");
static_assert(same_perm(PkH::alpha_perm[0], hs::alpha_perm[0]) and same_perm(PkH::alpha_perm[1], hs::alpha_perm[1]) and same_perm(PkH::alpha_perm[2], hs::alpha_perm[2]), "HestenesPacking alpha tables");
static_assert(same_perm(PkB::id_perm, bq::id_perm) and same_perm(PkB::i_perm, bq::i_perm) and same_perm(PkB::beta_perm, bq::beta_perm) and same_perm(PkB::T_perm, bq::T_perm) and same_perm(PkB::TJ_perm, bq::TJ_perm), "BiquatPacking tables must equal the biquat:: tables");
static_assert(same_perm(PkB::alpha_perm[0], bq::alpha_perm[0]) and same_perm(PkB::alpha_perm[1], bq::alpha_perm[1]) and same_perm(PkB::alpha_perm[2], bq::alpha_perm[2]), "BiquatPacking alpha tables");
// the two packings use different i, alpha_1 and beta tables (the T table happens to coincide)
static_assert(not same_perm(PkH::i_perm, PkB::i_perm) and not same_perm(PkH::beta_perm, PkB::beta_perm) and not same_perm(PkH::alpha_perm[0], PkB::alpha_perm[0]), "packings differ");

// Smooth analytic 4c spinor: every one of the four complex components is a Gaussian with its own centre, width and complex amplitude
struct Spin4c {
    std::array<Cx, 4> amp;
    std::array<double, 4> a;
    std::array<std::array<double, 3>, 4> ctr;
    explicit Spin4c(unsigned seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> u(-1.0, 1.0);
        for (int c = 0; c < 4; c++) {
            amp[c] = Cx(u(rng), u(rng));
            a[c] = 0.8 + 0.6 * std::abs(u(rng));
            for (int d = 0; d < 3; d++) ctr[c][d] = 0.4 * u(rng);
        }
    }
    Col operator()(const Coord<3> &r) const {
        Col v;
        for (int c = 0; c < 4; c++) {
            double r2 = 0.0;
            for (int d = 0; d < 3; d++) r2 += (r[d] - ctr[c][d]) * (r[d] - ctr[c][d]);
            v[c] = amp[c] * std::exp(-a[c] * r2);
        }
        return v;
    }
    Col deriv(int k, const Coord<3> &r) const {
        Col v = (*this)(r);
        for (int c = 0; c < 4; c++) v[c] *= -2.0 * a[c] * (r[k] - ctr[c][k]);
        return v;
    }
};

template <class Pk> static std::unique_ptr<Tree> project_col(MultiResolutionAnalysis<3> &mra, const Spin4c &s) {
    auto t = std::make_unique<Tree>(mra);
    AnalyticFunction<3, BQ> f([&s](const Coord<3> &r) { return Pk::pack(s(r)); });
    project<3, BQ>(prec, *t, f);
    return t;
}
template <class Pk> static Col value_at(Tree &t, const Coord<3> &r) { return Pk::unpack(t.evalf(r)); }

static const std::vector<Coord<3>> points = {{0.1, -0.2, 0.3}, {-0.3, 0.2, 0.0}, {0.5, 0.4, -0.4}, {0.0, 0.0, 0.0}, {-0.6, -0.5, 0.2}};

TEST_CASE("Same analytic spinors in both packings: equal projections, overlaps and T", "[mv_packing_cross], [cross_overlap]") {
    std::unique_ptr<MultiResolutionAnalysis<3>> mra(make_mra());
    Spin4c s1(61), s2(62);
    auto H1 = project_col<PkH>(*mra, s1), H2 = project_col<PkH>(*mra, s2);
    auto B1 = project_col<PkB>(*mra, s1), B2 = project_col<PkB>(*mra, s2);
    // the same physical column at every point, and the right physical column (compare with the analytic one)
    for (const Coord<3> &r : points) {
        REQUIRE(ref4c::dist(value_at<PkH>(*H1, r), value_at<PkB>(*B1, r)) < 1e-10);
        REQUIRE(ref4c::dist(value_at<PkB>(*B1, r), s1(r)) < 20 * prec);
    }
    // equal complex overlaps z = <U|Y> and w = <TU|Y>
    const mv::ZW zh = mv::hdot<PkH>(*H1, *H2), zb = mv::hdot<PkB>(*B1, *B2);
    INFO("z " << zh.z << " vs " << zb.z << ", w " << zh.w << " vs " << zb.w);
    REQUIRE(std::abs(zh.z - zb.z) < 1e-11);
    REQUIRE(std::abs(zh.w - zb.w) < 1e-11);
    REQUIRE(std::abs(zh.z) > 1e-3); // not a trivial comparison
    REQUIRE(std::abs(zh.w) > 1e-3);
    // negative control: the biquaternion tree read with the Hestenes policy is a different overlap
    const mv::ZW wrong = mv::hdot<PkH>(*B1, *B2);
    REQUIRE(std::abs(wrong.z - zb.z) + std::abs(wrong.w - zb.w) > 1e-3);
    // T on trees (perm_tree with the policy table) is the 4c T in both packings
    Tree TH(*mra), TB(*mra);
    perm_tree(*H1, TH, PkH::T_perm);
    perm_tree(*B1, TB, PkB::T_perm);
    for (const Coord<3> &r : points) {
        REQUIRE(ref4c::dist(value_at<PkH>(TH, r), ref4c::T4(s1(r))) < 20 * prec);
        REQUIRE(ref4c::dist(value_at<PkB>(TB, r), ref4c::T4(s1(r))) < 20 * prec);
    }
}

TEST_CASE("Same analytic spinors in both packings: unpacked h0 and the h0 Fock matrix agree", "[mv_packing_cross], [cross_dirac]") {
    std::unique_ptr<MultiResolutionAnalysis<3>> mra(make_mra());
    const double c = c_light, M = c * c;
    Spin4c s1(71), s2(72);
    auto H1 = project_col<PkH>(*mra, s1), H2 = project_col<PkH>(*mra, s2);
    auto B1 = project_col<PkB>(*mra, s1), B2 = project_col<PkB>(*mra, s2);
    ABGVOperator<3> D(*mra, 0.0, 0.0);
    Tree DH1(*mra), DH2(*mra), DB1(*mra), DB2(*mra);
    mv::apply_dirac<PkH>(DH1, D, *H1, M, 0.0, c);
    mv::apply_dirac<PkH>(DH2, D, *H2, M, 0.0, c);
    mv::apply_dirac<PkB>(DB1, D, *B1, M, 0.0, c);
    mv::apply_dirac<PkB>(DB2, D, *B2, M, 0.0, c);

    // explicit 4c: D0 psi = M beta psi - i c sum_k alpha_k d_k psi
    double scale = 0.0;
    for (const Coord<3> &r : points) {
        Col ref = ref4c::scaled(ref4c::beta4(s1(r)), M);
        for (int k = 0; k < 3; k++) ref = ref4c::plus(ref, ref4c::scaled(ref4c::cscaled(ref4c::alpha4(k, s1.deriv(k, r)), Cx(0, 1)), -c));
        const Col vh = value_at<PkH>(DH1, r), vb = value_at<PkB>(DB1, r);
        REQUIRE(ref4c::dist(vh, vb) < 1e-8); // same operator, same grids: round-off only
        for (int i = 0; i < 4; i++) scale = std::max(scale, std::abs(ref[i]));
        REQUIRE(ref4c::dist(vb, ref) < 50 * prec * M);
        // negative control: the Hestenes policy on the biquaternion tree gives a different spinor
    }
    REQUIRE(scale > 1.0);
    Tree wrong(*mra);
    mv::apply_dirac<PkH>(wrong, D, *B1, M, 0.0, c);
    double dmax = 0.0;
    for (const Coord<3> &r : points) dmax = std::max(dmax, ref4c::dist(value_at<PkB>(wrong, r), value_at<PkB>(DB1, r)));
    REQUIRE(dmax > 1e-3 * scale);

    // expanded Fock matrix of h0 over two representatives: F_ab = <U_a|h0 U_b>, <TU_a|h0 U_b>
    std::vector<Tree *> UH = {H1.get(), H2.get()}, DUH = {&DH1, &DH2}, UB = {B1.get(), B2.get()}, DUB = {&DB1, &DB2};
    const Mat FH = mv::expanded_matrix<PkH>(UH, DUH), FB = mv::expanded_matrix<PkB>(UB, DUB);
    INFO("max |F_H - F_B| = " << (FH - FB).cwiseAbs().maxCoeff() << " of " << FH.cwiseAbs().maxCoeff());
    REQUIRE((FH - FB).cwiseAbs().maxCoeff() < 1e-8 * M);
    REQUIRE(FH.cwiseAbs().maxCoeff() > 1.0);
    // Gram matrices, Loewdin columns and canonical energies
    const Mat GH = mv::expanded_matrix<PkH>(UH, UH), GB = mv::expanded_matrix<PkB>(UB, UB);
    REQUIRE((GH - GB).cwiseAbs().maxCoeff() < 1e-11);
    double smH = 0.0, smB = 0.0;
    const Mat CH = mv::lowdin_columns<PkH>(UH, &smH), CB = mv::lowdin_columns<PkB>(UB, &smB);
    REQUIRE((CH - CB).cwiseAbs().maxCoeff() < 1e-10);
    const mv::Canonical canH = mv::canonicalize(FH), canB = mv::canonicalize(FB);
    for (int j = 0; j < 2; j++) REQUIRE(std::abs(canH.eps[j] - canB.eps[j]) < 1e-8 * M);
    // rotated representatives are the same physical columns
    std::vector<std::unique_ptr<Tree>> RH, RB;
    mv::rotate_representatives<PkH>(prec, UH, CH, RH);
    mv::rotate_representatives<PkB>(prec, UB, CB, RB);
    for (int j = 0; j < 2; j++)
        for (const Coord<3> &r : points) REQUIRE(ref4c::dist(value_at<PkH>(*RH[j], r), value_at<PkB>(*RB[j], r)) < 1e-9);
}

TEST_CASE("Same analytic spinors in both packings: pair density and exchange agree", "[mv_packing_cross], [cross_pair]") {
    std::unique_ptr<MultiResolutionAnalysis<3>> mra(make_mra());
    Spin4c s1(81), s2(82);
    auto H1 = project_col<PkH>(*mra, s1), H2 = project_col<PkH>(*mra, s2);
    auto B1 = project_col<PkB>(*mra, s1), B2 = project_col<PkB>(*mra, s2);
    QTree kH(*mra), kB(*mra);
    mv::pair_density<PkH>(prec, kH, *H1, *H2);
    mv::pair_density<PkB>(prec, kB, *B1, *B2);
    // the pair density is built from h(U,Y), h(TU,Y) only, so it is the same field (Hamilton form) in both packings
    for (const Coord<3> &r : points) {
        const QT a = kH.evalf(r), b = kB.evalf(r);
        for (int i = 0; i < 4; i++) REQUIRE(std::abs(a[i] - b[i]) < 20 * prec);
        // and equals the explicit 4c h(u,y), h(Tu,y) at that point
        const Col u = s1(r), y = s2(r);
        const hs::Ham k = hs::from_storage(b);
        const Cx z = ref4c::h4(u, y), w = ref4c::h4(ref4c::T4(u), y);
        REQUIRE(std::abs(k[0] - z.real()) < 20 * prec);
        REQUIRE(std::abs(k[3] + z.imag()) < 20 * prec);
        REQUIRE(std::abs(k[2] + w.real()) < 20 * prec);
        REQUIRE(std::abs(k[1] - w.imag()) < 20 * prec);
    }
    // exchange target U (x) k, with and without the conjugated density: equal physical columns
    for (bool cj : {false, true}) {
        Tree eH(*mra), eB(*mra);
        mv::module_product<PkH>(prec, eH, *H1, kH, cj);
        mv::module_product<PkB>(prec, eB, *B1, kB, cj);
        for (const Coord<3> &r : points) REQUIRE(ref4c::dist(value_at<PkH>(eH, r), value_at<PkB>(eB, r)) < 20 * prec);
    }
}

} // namespace mv_packing_cross
