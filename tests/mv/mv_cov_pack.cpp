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
// Packed covariants Pi (convention G, src/mv/Covariants.h): slot table, Hestenes cross-check, trees, phase and partner rules, packing independence,
// save/load with the sidecar, analytic Yvon-Takabayasi angle. Tag [mv_cov_pack].
#include "catch2/catch_all.hpp"

#include "Sidecar.h"
#include "factory_functions.h"
#include "hestenes_fixtures.h"
#include "mv/Covariants.h"
#include "mv/biquat.h"
#include "mv_test_utils.h"
#include "packing_ref4c.h"

#include <cstdio>
#include <functional>
#include <random>
#include <unistd.h>

using namespace mv_test;
namespace mvn = mrcpp::mv;
using HPk = mrcpp::mv::hestenes::HestenesPacking;
using BPk = mrcpp::mv::biquat::BiquatPacking;

namespace mv_cov_pack {

using hs_fix::make_mra;
using hs_fix::RandSpinor;
using Tree = FunctionTree<3, BQ>;
using Fn = std::function<BQ(const Coord<3> &)>;

static BQ random_spinor(std::mt19937 &rng) {
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    BQ x;
    for (int c = 0; c < 8; c++) x[c] = u(rng);
    return x;
}
/// reversion of an even multivector: sign (-1)^{g(g-1)/2} of each blade of grade g
static BQ reversion(const BQ &m) {
    BQ r;
    for (int i = 0; i < 8; i++) {
        int g = 0;
        for (unsigned t = mvn::Even13::blades[i]; t; t &= t - 1) g++;
        r[i] = ((g * (g - 1) / 2) % 2 == 0 ? 1.0 : -1.0) * m[i];
    }
    return r;
}
/// sigma_3 = gamma_3 gamma_0 = - gamma_0 gamma_3 (blade 3 of Even13)
static BQ sigma3() {
    BQ s;
    s[3] = -1.0;
    return s;
}
/// Covariants of DiracSetA / DiracSetB at one point
template <class Pk> static std::array<double, 16> set_values(const BQ &x) {
    constexpr auto fa = mvn::make_forms<mvn::DiracSetA<Pk>>();
    constexpr auto fb = mvn::make_forms<mvn::DiracSetB<Pk>>();
    std::array<double, 16> v{};
    for (int c = 0; c < 8; c++) {
        v[c] = mvn::eval_form(fa[c], x);
        v[8 + c] = mvn::eval_form(fb[c], x);
    }
    return v;
}
static double max_abs_diff(const BQ &a, const BQ &b) {
    double m = 0.0;
    for (int c = 0; c < 8; c++) m = std::max(m, std::abs(a[c] - b[c]));
    return m;
}

TEST_CASE("Packed covariants: point formula equals the slot table", "[mv_cov_pack], [cov_pack_points]") {
    // T-P1: A[0] = J^0, A[1..3] = J, A[4] = s, A[5..7] = K; B[0] = K^0, B[1] = p. Slots: s, -J, -K^z, +K^y, -K^x, sigma_beta p.
    auto check = [](auto tag) {
        using Pk = decltype(tag);
        std::mt19937 rng(20241);
        for (int n = 0; n < 200; n++) {
            const BQ x = random_spinor(rng);
            const auto v = set_values<Pk>(x);
            const BQ P = mvn::covariant_pack_point<Pk>(x);
            REQUIRE(P[0] == Catch::Approx(v[4]).margin(1e-13));
            for (int k = 0; k < 3; k++) REQUIRE(P[1 + k] == Catch::Approx(-v[1 + k]).margin(1e-13));
            REQUIRE(P[4] == Catch::Approx(-v[7]).margin(1e-13));
            REQUIRE(P[5] == Catch::Approx(v[6]).margin(1e-13));
            REQUIRE(P[6] == Catch::Approx(-v[5]).margin(1e-13));
            REQUIRE(P[7] == Catch::Approx(mvn::sigma_beta * v[9]).margin(1e-13));
        }
    };
    SECTION("Hestenes packing") { check(HPk{}); }
    SECTION("Biquaternion packing") { check(BPk{}); }
}

TEST_CASE("Packed covariants: Hestenes cross-check by geometric products", "[mv_cov_pack], [cov_pack_hestenes]") {
    // T-P2: psi~ = reversion, psi^dagger = conj (gamma_0 sandwich of the reversion). s = <psi psi~>_0, p_H = I-part of psi psi~ (this fixes sigma_beta),
    // grade 2 of psi psi^dagger holds J (as the coefficient of gamma_0 gamma_k: +J^k, i.e. -J^k sigma_k with sigma_k = gamma_k gamma_0, which is why the slot stores -J),
    // grade 2 of psi sigma_3 psi^dagger = K^k sigma_k (blade g0k coefficient -K^k = the slots 6, -5, 4).
    std::mt19937 rng(777);
    for (int n = 0; n < 200; n++) {
        const BQ x = random_spinor(rng);
        const BQ P = mvn::covariant_pack_point<HPk>(x);
        const BQ pp = x * reversion(x), pd = x * mvn::conj(x), ks = x * sigma3() * mvn::conj(x);
        REQUIRE(P[0] == Catch::Approx(pp[0]).margin(1e-13));
        REQUIRE(P[7] == Catch::Approx(pp[7]).margin(1e-13));
        for (int k = 0; k < 3; k++) REQUIRE(P[1 + k] == Catch::Approx(-pd[1 + k]).margin(1e-13));
        REQUIRE(P[6] == Catch::Approx(ks[1]).margin(1e-13));
        REQUIRE(P[5] == Catch::Approx(-ks[2]).margin(1e-13));
        REQUIRE(P[4] == Catch::Approx(ks[3]).margin(1e-13));
        // sigma_beta: p_H = sigma_beta p_code with p_code the DiracSetB pseudoscalar
        REQUIRE(pp[7] == Catch::Approx(mvn::sigma_beta * set_values<HPk>(x)[9]).margin(1e-13));
    }
}

/// Pi of the projected spinor and the direct covariant trees, built as the drivers do (Pi at 0.1 prec)
struct PackCase {
    std::unique_ptr<Tree> X, Pi, A, B;
};
template <class Pk> static PackCase make_case(Fn fn, double p, std::unique_ptr<MultiResolutionAnalysis<3>> &mra) {
    PackCase c;
    c.X = std::make_unique<Tree>(*mra);
    c.Pi = std::make_unique<Tree>(*mra);
    c.A = std::make_unique<Tree>(*mra);
    c.B = std::make_unique<Tree>(*mra);
    AnalyticFunction<3, BQ> f(fn);
    project<3, BQ>(p, *c.X, f);
    mvn::covariant_pack<Pk>(0.1 * p, *c.Pi, *c.X);
    mvn::covariants<mvn::DiracSetA<Pk>>(p, *c.A, *c.X);
    mvn::covariants<mvn::DiracSetB<Pk>>(p, *c.B, *c.X);
    return c;
}
static std::vector<Coord<3>> sample_points(double scale, int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<Coord<3>> pts;
    for (int i = 0; i < n; i++) pts.push_back({scale * 1.2 * u(rng), scale * 1.2 * u(rng), scale * 1.2 * u(rng)});
    return pts;
}

TEST_CASE("Packed covariants on trees: J0, rho, beta, K0 and the Fierz residual", "[mv_cov_pack], [cov_pack_tree]") {
    // T-P3 and T-P4. tolerance 20 prec max(J^0) for J^0, rho, K^0 and F/max(J^0)^2; beta: the error of rho/ rho_pt propagates (delta / rho), so 20 prec max(J^0) / rho_pt
    std::unique_ptr<MultiResolutionAnalysis<3>> mra(make_mra());
    auto check = [&](Fn fn, double scale, double p) {
        PackCase c = make_case<HPk>(fn, p, mra);
        const auto pts = sample_points(scale, 100, 5);
        double j0max = 0.0;
        for (const Coord<3> &r : pts) j0max = std::max(j0max, c.A->evalf(r)[0]);
        REQUIRE(j0max > 0.0);
        const double tol = 20.0 * p * j0max;
        for (const Coord<3> &r : pts) {
            const BQ a = c.A->evalf(r), b = c.B->evalf(r);
            const mvn::CovariantPoint q = mvn::unpack_covariant_pack(c.Pi->evalf(r), 0.0);
            const double rho_ref = std::sqrt(a[4] * a[4] + b[1] * b[1]);
            REQUIRE(q.J0 == Catch::Approx(a[0]).margin(tol));
            REQUIRE(q.rho == Catch::Approx(rho_ref).margin(tol));
            REQUIRE(q.K0 == Catch::Approx(b[0]).margin(tol));
            if (rho_ref > 1.0e-3 * j0max) REQUIRE(q.beta == Catch::Approx(std::atan2(mvn::sigma_beta * b[1], a[4])).margin(tol / rho_ref));
            REQUIRE(q.fierz <= 20.0 * p * j0max * j0max);
        }
    };
    SECTION("H-like 1s, Z = 1") { check([](const Coord<3> &r) { return HPk::pack(hs_fix::dirac_1s_column(1.0, r)); }, 1.0, 1.0e-4); }
    SECTION("H-like 1s, Z = 80") { check([](const Coord<3> &r) { return HPk::pack(hs_fix::dirac_1s_column(80.0, r)); }, 1.0 / 80.0, 1.0e-3); }
    SECTION("random 8-channel spinor") {
        RandSpinor rs(11);
        check([rs](const Coord<3> &r) { return rs(r); }, 1.0, 1.0e-4);
    }
}

TEST_CASE("Packed covariants: phase invariance and the Kramers partner rule", "[mv_cov_pack], [cov_pack_symmetry]") {
    const double theta = 0.7;
    auto rotate = [theta](const BQ &x, auto tag) {
        using Pk = decltype(tag);
        return x * std::cos(theta) + mvn::hestenes::apply_perm(Pk::i_perm, x) * std::sin(theta);
    };
    auto points = [&](auto tag) {
        using Pk = decltype(tag);
        std::mt19937 rng(31);
        for (int n = 0; n < 200; n++) {
            const BQ x = random_spinor(rng);
            const BQ P = mvn::covariant_pack_point<Pk>(x);
            // T-P5: exactly invariant
            REQUIRE(max_abs_diff(mvn::covariant_pack_point<Pk>(rotate(x, tag)), P) < 1e-13);
            // T-P6: Pi(T x) = 2 Pi[0] e0 - Pi, pair sum = 2 s in slot 0 and nothing else
            const BQ PT = mvn::covariant_pack_point<Pk>(mvn::hestenes::apply_perm(Pk::T_perm, x));
            BQ expect = P * -1.0;
            expect[0] = P[0];
            REQUIRE(max_abs_diff(PT, expect) < 1e-13);
            const BQ sum = P + PT;
            for (int c = 1; c < 8; c++) REQUIRE(std::abs(sum[c]) < 1e-13);
            REQUIRE(sum[0] == Catch::Approx(2.0 * P[0]).margin(1e-13));
        }
    };
    SECTION("points, Hestenes packing") { points(HPk{}); }
    SECTION("points, Biquaternion packing") { points(BPk{}); }
    SECTION("trees") {
        const double p = 1.0e-4;
        std::unique_ptr<MultiResolutionAnalysis<3>> mra(make_mra());
        RandSpinor rs(19);
        Fn fn = [rs](const Coord<3> &r) { return rs(r); };
        Fn fr = [rs, rotate](const Coord<3> &r) { return rotate(rs(r), HPk{}); };
        PackCase c = make_case<HPk>(fn, p, mra), cr = make_case<HPk>(fr, p, mra);
        Tree TX(*mra), PiT(*mra);
        mvn::perm_add<BQ>(p, TX, {{1.0, HPk::T_perm, c.X.get()}});
        mvn::covariant_pack<HPk>(0.1 * p, PiT, TX);
        const auto pts = sample_points(1.0, 100, 8);
        double j0max = 0.0;
        for (const Coord<3> &r : pts) j0max = std::max(j0max, c.A->evalf(r)[0]);
        for (const Coord<3> &r : pts) {
            const BQ P = c.Pi->evalf(r);
            BQ expect = P * -1.0;
            expect[0] = P[0];
            REQUIRE(max_abs_diff(cr.Pi->evalf(r), P) < 10.0 * p * j0max);
            REQUIRE(max_abs_diff(PiT.evalf(r), expect) < 10.0 * p * j0max);
        }
    }
}

TEST_CASE("Packed covariants do not depend on the packing", "[mv_cov_pack], [cov_pack_packing]") {
    // T-P7: the same physical spinor in the Hestenes and in the biquaternion packing gives the same Pi
    const double p = 1.0e-4;
    std::unique_ptr<MultiResolutionAnalysis<3>> mra(make_mra());
    Fn fh = [](const Coord<3> &r) { return HPk::pack(hs_fix::dirac_1s_column(1.0, r)); };
    Fn fb = [](const Coord<3> &r) { return BPk::pack(hs_fix::dirac_1s_column(1.0, r)); };
    PackCase h = make_case<HPk>(fh, p, mra), b = make_case<BPk>(fb, p, mra);
    const auto pts = sample_points(1.0, 100, 3);
    double j0max = 0.0;
    for (const Coord<3> &r : pts) j0max = std::max(j0max, h.A->evalf(r)[0]);
    for (const Coord<3> &r : pts) REQUIRE(max_abs_diff(h.Pi->evalf(r), b.Pi->evalf(r)) < 10.0 * p * j0max);
}

TEST_CASE("Packed covariants: save and load, sidecar round trip", "[mv_cov_pack], [cov_pack_saveload]") {
    // T-P8: Pi saveTree/loadTree is exact; the sidecar written by the driver code is read back by the cov_maps reader
    const double p = 1.0e-4;
    std::unique_ptr<MultiResolutionAnalysis<3>> mra(make_mra());
    RandSpinor rs(23);
    Fn fn = [rs](const Coord<3> &r) { return rs(r); };
    PackCase c = make_case<HPk>(fn, p, mra);
    const std::string stem = "mv_cov_pack_" + std::to_string(static_cast<long>(::getpid()));
    const std::string file = stem + "_P0.tree";
    c.Pi->saveTree(file);
    Tree b(*mra);
    b.loadTree(file);
    std::remove(file.c_str());
    b.mwTransform(BottomUp);
    b.calcSquareNorm();
    SECTION("exact coefficients") {
        REQUIRE(b.getNNodes() == c.Pi->getNNodes());
        TreeIterator<3, BQ> it(*c.Pi);
        it.setReturnGenNodes(false);
        int compared = 0;
        while (it.next()) {
            MWNode<3, BQ> &na = it.getNode();
            if (not na.hasCoefs()) continue;
            MWNode<3, BQ> *nb = b.findNode(na.getNodeIndex());
            REQUIRE(nb != nullptr);
            for (int j = 0; j < na.getNCoefs(); j++) REQUIRE(nb->getCoefs()[j] == na.getCoefs()[j]);
            compared++;
        }
        REQUIRE(compared > 0);
    }
    SECTION("sidecar") {
        const mrcpp::bench::System sys = mrcpp::bench::make_system("lih", 3.0);
        mrcpp::bench::SaveInfo I;
        I.sys = &sys;
        I.prec = 1.0e-5;
        I.pack_prec = 1.0e-6;
        I.c = 137.035999084;
        I.etot = -7.5;
        I.k = 7;
        I.iters = 12;
        I.nodes = 1234;
        I.type = "1H";
        I.status = "ok";
        I.converged = true;
        I.eps = {-2.4, -0.3};
        I.gauge = {{0.1, 0.5, 0.2}, {-0.2, 0.5, 0.3}};
        mrcpp::bench::write_sidecar(".", stem, I, {stem + "_P0.tree", stem + "_P1.tree"}, {});
        const mrcpp::bench::Sidecar s = mrcpp::bench::read_sidecar(stem + ".json", false);
        std::remove((stem + ".json").c_str());
        REQUIRE(s.content == "covariant_pack_v1");
        REQUIRE(s.convention == "G");
        REQUIRE(s.sigma_beta == static_cast<int>(mvn::sigma_beta));
        REQUIRE(s.converged);
        REQUIRE(s.npairs == 2);
        REQUIRE(s.files.size() == 2);
        REQUIRE(s.files[1] == stem + "_P1.tree");
        REQUIRE(s.prec == Catch::Approx(1.0e-5));
        REQUIRE(s.c == Catch::Approx(137.035999084));
        REQUIRE(s.packing == "1H");
    }
    SECTION("an unconverged sidecar is refused unless forced") {
        const mrcpp::bench::System sys = mrcpp::bench::make_system("hlike", 1.0);
        mrcpp::bench::SaveInfo I;
        I.sys = &sys;
        I.prec = 1.0e-4;
        I.pack_prec = 1.0e-5;
        I.c = 137.035999084;
        I.etot = -0.5;
        I.k = 7;
        I.iters = 3;
        I.nodes = 10;
        I.type = "1H";
        I.status = "fail";
        I.converged = false;
        I.eps = {-0.5};
        I.gauge = {{0.5, 0.5, 0.0}};
        mrcpp::bench::write_sidecar(".", stem + "_u", I, {stem + "_u_P0.tree"}, {});
        const mrcpp::bench::Sidecar s = mrcpp::bench::read_sidecar(stem + "_u.json", true);
        std::remove((stem + "_u.json").c_str());
        REQUIRE_FALSE(s.converged);
    }
}

TEST_CASE("Packed covariants: analytic Yvon-Takabayasi angle of the point-nucleus 1s", "[mv_cov_pack], [cov_pack_beta]") {
    // T-P9: tan(beta_code) = -2 kappa cos(theta) / (1 - kappa^2); beta from Pi is atan2(sigma_beta p_code, s)
    std::unique_ptr<MultiResolutionAnalysis<3>> mra(make_mra());
    struct Case {
        double Z, p;
    };
    for (const Case cs : {Case{1.0, 1.0e-4}, Case{36.0, 1.0e-4}, Case{80.0, 1.0e-3}}) {
        DYNAMIC_SECTION("Z = " << cs.Z) {
            const double kap = hs_fix::dirac_1s_kappa(cs.Z);
            PackCase c = make_case<HPk>([cs](const Coord<3> &r) { return HPk::pack(hs_fix::dirac_1s_column(cs.Z, r)); }, cs.p, mra);
            for (double rr : {0.3, 0.6, 1.0})
                for (double th : {0.4, 1.2, 2.0, 2.8}) {
                    const double R = rr / cs.Z, ph = 0.7;
                    const Coord<3> r{R * std::sin(th) * std::cos(ph), R * std::sin(th) * std::sin(ph), R * std::cos(th)};
                    const mvn::CovariantPoint q = mvn::unpack_covariant_pack(c.Pi->evalf(r), 0.0);
                    const double expected = std::atan2(-mvn::sigma_beta * 2.0 * kap * std::cos(th), 1.0 - kap * kap);
                    REQUIRE(q.beta == Catch::Approx(expected).margin(20.0 * cs.p));
                }
        }
    }
}

} // namespace mv_cov_pack
