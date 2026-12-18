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
#include "hestenes_fixtures.h"
#include "mv/Covariants.h"
#include "mv/KramersGauge.h"
#include "mv/biquat.h"
#include "mv_test_utils.h"
#include "operators/ABGVOperator.h"
#include "operators/PoissonOperator.h"
#include "packing_ref4c.h"

#include <chrono>

using namespace mv_test;

namespace mv_kramers {

using Alg = mv::Even30;
using QTree = FunctionTree<3, QT>;
using CTree = FunctionTree<3, ComplexDouble>;
using Spinor4 = std::array<std::unique_ptr<CTree>, 4>;
static constexpr std::array<mv::SignedPerm<4>, 3> Eperm = {mv::left_mult<Alg>(0b011, -1), mv::left_mult<Alg>(0b101, -1), mv::left_mult<Alg>(0b110, -1)};

// quaternion units from the verified map (1, i, j, k) = (1, e23, -e13, -e12)
static QT qunit(char u) {
    QT m;
    if (u == '1') m[0] = 1;
    if (u == 'i') m[3] = 1;
    if (u == 'j') m[2] = -1;
    if (u == 'k') m[1] = -1;
    return m;
}
// (a,b,c,d) of q = a + b i + c j + d k  ->  complex pair (z1, z2) with q = z1 + j z2
static void to_complex(const QT &q, ComplexDouble &z1, ComplexDouble &z2) {
    double a = q[0], b = q[3], c = -q[2], d = -q[1];
    z1 = ComplexDouble(a, b);
    z2 = ComplexDouble(c, -d);
}

// kinetic-balance small part  q_S = D q_L / (2c),  D = sum_a e_a d_a (left), derivative from the analytic gradient
static QT small_part(const QT &dqx, const QT &dqy, const QT &dqz, double c) {
    QT e12 = QT(), e13 = QT(), e23 = QT();
    e12[1] = 1; e13[2] = 1; e23[3] = 1;
    // e_x = -e12, e_y = -e13, e_z = -e23
    QT r = (-1.0) * (e12 * dqx + e13 * dqy + e23 * dqz);
    return r / (2.0 * c);
}
// two synthetic Kramers pairs (no SCF): large components and analytic gradients
static void pair_fn(int n, const Coord<3> &r, double c, QT &L, QT &S) {
    double x = r[0], y = r[1], z = r[2];
    QT dx, dy, dz;
    if (n == 1) { // q = e^{-r^2}
        double g = std::exp(-(x * x + y * y + z * z));
        L[0] = g;
        dx[0] = -2 * x * g; dy[0] = -2 * y * g; dz[0] = -2 * z * g;
    } else { // q = e^{-r^2/2} (z + y e12 - x e13)   [= z + x j - y k]
        double h = std::exp(-0.5 * (x * x + y * y + z * z));
        L[0] = z * h; L[1] = y * h; L[2] = -x * h;
        dx[0] = -x * z * h; dx[1] = -x * y * h; dx[2] = (x * x - 1.0) * h;
        dy[0] = -y * z * h; dy[1] = (1.0 - y * y) * h; dy[2] = x * y * h;
        dz[0] = (1.0 - z * z) * h; dz[1] = -z * y * h; dz[2] = z * x * h;
    }
    S = small_part(dx, dy, dz, c);
}

static double secs(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

static void run(double prec) {
    const double c = c_light;
    BoundingBox<3> box(-2, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(7);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    PoissonOperator Pois(mra, prec);

    // 2q trees: pair 1 (the exchanging pair) and target Q = pair 2 (large, small)
    QTree p1L(mra), p1S(mra), uL(mra), uS(mra);
    { AnalyticFunction<3, QT> f([&](const Coord<3> &r) { QT L, S; pair_fn(1, r, c, L, S); return L; }); project<3, QT>(prec, p1L, f); }
    { AnalyticFunction<3, QT> f([&](const Coord<3> &r) { QT L, S; pair_fn(1, r, c, L, S); return S; }); project<3, QT>(prec, p1S, f); }
    { AnalyticFunction<3, QT> f([&](const Coord<3> &r) { QT L, S; pair_fn(2, r, c, L, S); return L; }); project<3, QT>(prec, uL, f); }
    { AnalyticFunction<3, QT> f([&](const Coord<3> &r) { QT L, S; pair_fn(2, r, c, L, S); return S; }); project<3, QT>(prec, uS, f); }

    // ---- 2q path: K = Q1 C[X],  X = q1L^dagger uL + q1S^dagger uS  (two products, one add, one Poisson, two products)
    auto t0 = std::chrono::steady_clock::now();
    QTree d1L(mra), d1S(mra), XL(mra), XS(mra), X(mra), CX(mra), KL(mra), KS(mra);
    perm_tree(p1L, d1L, conj_perm<QT>());
    perm_tree(p1S, d1S, conj_perm<QT>());
    multiply<3, QT>(prec, XL, QT(1.0), d1L, uL);
    multiply<3, QT>(prec, XS, QT(1.0), d1S, uS);
    lincomb<QT>(prec, X, {{1.0, &XL}, {1.0, &XS}});
    apply(prec, CX, Pois, X);
    multiply<3, QT>(prec, KL, QT(1.0), p1L, CX);
    multiply<3, QT>(prec, KS, QT(1.0), p1S, CX);
    const double t_2q = secs(t0);

    // exact algebraic zero: vector part of X_11 = q1L^dagger q1L + q1S^dagger q1S
    {
        QTree a(mra), b(mra), s(mra);
        multiply<3, QT>(prec, a, QT(1.0), d1L, p1L);
        multiply<3, QT>(prec, b, QT(1.0), d1S, p1S);
        lincomb<QT>(prec, s, {{1.0, &a}, {1.0, &b}});
        const double n2 = s.getSquareNorm();
        REQUIRE(channel_sq<QT>(s, {1, 2, 3}) <= 1.0e-28 * n2);
        REQUIRE(channel_sq<QT>(s, {0}) > 0.5 * n2); // the scalar part is rho_1
    }

    // ---- 4c path: complex trees, both pair members, K = sum_{p} p C[p^dagger u]
    auto mk = [&](Spinor4 &s, int n, bool target) {
        for (int comp = 0; comp < 4; comp++) {
            s[comp] = std::make_unique<CTree>(mra);
            project<3, ComplexDouble>(prec, *s[comp], [=](const Coord<3> &r) -> ComplexDouble {
                QT L, S;
                pair_fn(n, r, c_light, L, S);
                ComplexDouble z1, z2;
                to_complex(comp < 2 ? L : S, z1, z2);
                return (comp % 2 == 0) ? z1 : z2;
            });
        }
        (void)target;
    };
    Spinor4 a, u, b;
    mk(a, 1, false);
    mk(u, 2, true);
    auto t1 = std::chrono::steady_clock::now();
    // Kramers partner (-phi1*, phi0*, -phi3*, phi2*) as in b0_helike
    auto conj_copy = [&](CTree &out, double cc, CTree &in) {
        FunctionTreeVector<3, ComplexDouble> v;
        v.push_back({ComplexDouble(cc, 0.0), &in});
        add(prec, out, v, -1, false, true);
    };
    for (int j = 0; j < 4; j++) b[j] = std::make_unique<CTree>(mra);
    conj_copy(*b[0], -1.0, *a[1]); conj_copy(*b[1], +1.0, *a[0]); conj_copy(*b[2], -1.0, *a[3]); conj_copy(*b[3], +1.0, *a[2]);
    Spinor4 K;
    std::vector<std::unique_ptr<CTree>> keep;
    std::array<std::vector<std::unique_ptr<CTree>>, 4> contrib; // p_j C[t_p] for both partners; summed once (never read an unfilled tree)
    for (Spinor4 *pp : {&a, &b}) {
        // transition density t = sum_b conj(p_b) u_b : four conjugating products, one add
        FunctionTreeVector<3, ComplexDouble> tv;
        for (int j = 0; j < 4; j++) {
            keep.push_back(std::make_unique<CTree>(mra));
            multiply(prec, *keep.back(), ComplexDouble(1.0, 0.0), *(*pp)[j], *u[j], -1, false, false, true);
            tv.push_back({ComplexDouble(1.0, 0.0), keep.back().get()});
        }
        CTree t(mra), Ct(mra);
        add(prec, t, tv);
        apply(prec, Ct, Pois, t);
        for (int j = 0; j < 4; j++) {
            contrib[j].push_back(std::make_unique<CTree>(mra));
            multiply(prec, *contrib[j].back(), ComplexDouble(1.0, 0.0), *(*pp)[j], Ct);
        }
    }
    for (int j = 0; j < 4; j++) {
        K[j] = std::make_unique<CTree>(mra);
        FunctionTreeVector<3, ComplexDouble> sv;
        for (auto &t : contrib[j]) sv.push_back({ComplexDouble(1.0, 0.0), t.get()});
        add(prec, *K[j], sv);
    }
    const double t_4c = secs(t1);

    // ---- compare through the bridge, pointwise and through the exchange expectation value <u|K u>
    double kn = 0.0, dn = 0.0;
    for (Coord<3> p : {Coord<3>{0.1, -0.2, 0.3}, Coord<3>{-0.4, 0.2, 0.1}, Coord<3>{0.3, 0.3, -0.2}, Coord<3>{0.0, 0.5, 0.5}}) {
        QT kl = KL.evalf(p), ks = KS.evalf(p);
        ComplexDouble z1, z2, z3, z4;
        to_complex(kl, z1, z2);
        to_complex(ks, z3, z4);
        ComplexDouble want[4] = {z1, z2, z3, z4};
        for (int j = 0; j < 4; j++) {
            ComplexDouble got = K[j]->evalf(p);
            kn += std::norm(want[j]);
            dn += std::norm(got - want[j]);
        }
    }
    const double rel = std::sqrt(dn / kn);
    // exchange expectation value  <u|K u> (real part): 2q scalar channel against 4c Re sum
    const double e2 = dot(uL, KL)[0] + dot(uS, KS)[0];
    double e4 = 0.0;
    for (int j = 0; j < 4; j++) e4 += std::real(dot(*u[j], *K[j]));
    WARN("S1 prec=" << prec << "  K(2q) vs K(4c) pointwise rel diff = " << rel << "   <u|K u>: 2q " << e2 << "  4c " << e4 << "  diff " << e2 - e4 << "   time 2q " << t_2q << " s, 4c " << t_4c << " s");
    REQUIRE(rel <= 10 * prec);
    REQUIRE(e2 == Catch::Approx(e4).epsilon(10 * prec));

    // right-linearity K[Q u] = K[Q] u with u = (1 + i + j + k)/2 : Kramers symmetry of the pair operator
    {
        QTree tmp[4] = {QTree(mra), QTree(mra), QTree(mra), QTree(mra)};
        auto rm = [&](QTree &in, QTree &out) { // out = in (1 + i + j + k)/2
            QTree r1(mra), r2(mra), r3(mra);
            perm_tree(in, r1, mv::right_mult<Alg>(0b110));      // in i
            perm_tree(in, r2, mv::right_mult<Alg>(0b101, -1));  // in j
            perm_tree(in, r3, mv::right_mult<Alg>(0b011, -1));  // in k
            lincomb<QT>(prec, out, {{0.5, &in}, {0.5, &r1}, {0.5, &r2}, {0.5, &r3}});
        };
        QTree uL2(mra), uS2(mra), XL2(mra), XS2(mra), X2(mra), CX2(mra), KL2(mra), KS2(mra), KLu(mra), KSu(mra), dL(mra), dS(mra);
        rm(uL, uL2);
        rm(uS, uS2);
        multiply<3, QT>(prec, XL2, QT(1.0), d1L, uL2);
        multiply<3, QT>(prec, XS2, QT(1.0), d1S, uS2);
        lincomb<QT>(prec, X2, {{1.0, &XL2}, {1.0, &XS2}});
        apply(prec, CX2, Pois, X2);
        multiply<3, QT>(prec, KL2, QT(1.0), p1L, CX2);
        multiply<3, QT>(prec, KS2, QT(1.0), p1S, CX2);
        rm(KL, KLu);
        rm(KS, KSu);
        lincomb<QT>(prec, dL, {{1.0, &KL2}, {-1.0, &KLu}});
        lincomb<QT>(prec, dS, {{1.0, &KS2}, {-1.0, &KSu}});
        const double kn2 = KL.getSquareNorm() + KS.getSquareNorm();
        const double r2 = std::sqrt((dL.getSquareNorm() + dS.getSquareNorm()) / kn2);
        WARN("S1 right-linearity K[Q u] - K[Q] u : relative " << r2);
        REQUIRE(r2 <= 10 * prec);
    }
}

TEST_CASE("Kramers pair exchange as one quaternion product agrees with the 4-complex two-path exchange", "[mv_kramers]") {
    SECTION("prec 1e-4") { run(1.0e-4); }
    SECTION("prec 1e-5") { run(1.0e-5); }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Kramers gauge: keep the member of the pair with J_z = +1/2 (src/mv/KramersGauge.h)
// ---------------------------------------------------------------------------------------------------------------------------------
using HPk = mv::hestenes::HestenesPacking;
using BPk = mv::biquat::BiquatPacking;
using Cx = std::complex<double>;
using BTree = mv::BTree;

/// U z + (T U) w with the complex scalars acting through the physical i of the packing
template <class Pk> static BQ comb(const BQ &U, Cx z, const BQ &TU, Cx w) {
    if constexpr (std::is_same<Pk, HPk>::value) return mv::hestenes::complex_combination(U, z, TU, w);
    else return mv::biquat::complex_combination(U, z, TU, w);
}

/// all 16 real covariants (DiracSetA then DiracSetB) of one spinor
template <class Pk> static std::array<double, 16> covariants16(const BQ &X) {
    constexpr auto fa = mv::make_forms<mv::DiracSetA<Pk>>();
    constexpr auto fb = mv::make_forms<mv::DiracSetB<Pk>>();
    std::array<double, 16> r{};
    for (int c = 0; c < 8; c++) {
        r[c] = mv::eval_form(fa[c], X);
        r[8 + c] = mv::eval_form(fb[c], X);
    }
    return r;
}

template <class Pk> static void check_gauge_algebra() {
    std::mt19937 rng(515);
    for (int n = 0; n < 20; n++) {
        const ref4c::Col v = ref4c::random_column(rng);
        const BQ X = Pk::pack(v);
        const BQ TX = mv::hestenes::apply_perm(Pk::T_perm, X);
        const auto c0 = covariants16<Pk>(X);
        // (1) a right phase rotation e^{i gamma} leaves every covariant (J, K, s, p, hence beta) unchanged
        for (double gam : {0.3, 1.7, -2.4}) {
            const BQ Y = comb<Pk>(X, Cx(std::cos(gam), std::sin(gam)), TX, Cx(0.0, 0.0));
            const auto c1 = covariants16<Pk>(Y);
            for (int c = 0; c < 16; c++) REQUIRE(c1[c] == Catch::Approx(c0[c]).margin(1.0e-10));
        }
        // (2) the partner T X: J^0, s are even; J (A[1..3]), K (A[5..7]) and p (B[1] = c[9]) are odd, so the pair sums of J, K and p vanish
        const auto c2 = covariants16<Pk>(TX);
        REQUIRE(c2[0] == Catch::Approx(c0[0]).margin(1.0e-10));
        REQUIRE(c2[4] == Catch::Approx(c0[4]).margin(1.0e-10));
        for (int c : {1, 2, 3, 5, 6, 7, 9}) REQUIRE(c2[c] + c0[c] == Catch::Approx(0.0).margin(1.0e-10));
    }
}

TEST_CASE("Kramers gauge: phase invariance and time-reversal parity of the covariants (algebra)", "[mv_kramers_gauge], [kramers_gauge_algebra]") {
    SECTION("Hestenes packing") { check_gauge_algebra<HPk>(); }
    SECTION("Biquaternion packing") { check_gauge_algebra<BPk>(); }
}

template <class Pk> static void check_gauge_trees() {
    // Omega = +1/2 state with smooth shapes: (g, 0, i k z g, i k (x + i y) g), g = exp(-r^2); lower = i k g sigma.r chi_up
    const double kap = 0.3, p = 1.0e-4;
    std::unique_ptr<MultiResolutionAnalysis<3>> mra(hs_fix::make_mra());
    auto column = [kap](const Coord<3> &r) {
        const double g = std::exp(-(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]));
        return ref4c::Col{Cx(g, 0.0), Cx(0.0, 0.0), Cx(0.0, kap * g * r[2]), Cx(-kap * g * r[1], kap * g * r[0])};
    };
    const Cx z(0.6 * std::cos(0.4), 0.6 * std::sin(0.4)), w(0.8 * std::cos(-1.1), 0.8 * std::sin(-1.1)); // |z|^2 + |w|^2 = 1
    BTree plus(*mra), mixed(*mra);
    {
        AnalyticFunction<3, BQ> fp([&](const Coord<3> &r) { return Pk::pack(column(r)); });
        project<3, BQ>(p, plus, fp);
        AnalyticFunction<3, BQ> fm([&](const Coord<3> &r) {
            const BQ X = Pk::pack(column(r));
            return comb<Pk>(X, z, mv::hestenes::apply_perm(Pk::T_perm, X), w);
        });
        project<3, BQ>(p, mixed, fm);
    }
    const double nrm = mixed.getSquareNorm();
    mixed.rescale(BQ(1.0 / std::sqrt(nrm)));
    plus.rescale(BQ(1.0 / std::sqrt(plus.getSquareNorm())));
    ABGVOperator<3> D(*mra, 0.0, 0.0);
    std::vector<mv::GaugeInfo> info;
    std::vector<std::unique_ptr<BTree>> fixed = mv::fix_kramers_gauge<Pk>(p, D, {&mixed}, &info);
    // <J_z> before = (|z|^2 - |w|^2) / 2, after = +1/2
    REQUIRE(info[0].jz_before == Catch::Approx(0.5 * (0.36 - 0.64)).margin(50 * p));
    REQUIRE(info[0].jz_after == Catch::Approx(0.5).margin(50 * p));
    // the fixed representative is the Omega = +1/2 state up to a phase: |<plus|fixed>| = 1, <T plus|fixed> = 0
    const mv::ZW ov = mv::hdot<Pk>(plus, *fixed[0]);
    REQUIRE(std::abs(ov.z) == Catch::Approx(1.0).margin(50 * p));
    REQUIRE(std::abs(ov.w) == Catch::Approx(0.0).margin(50 * p));
    // and J_z of the result is +1/2 again when measured on the result itself
    BTree JzU(*mra);
    mv::apply_Jz<Pk>(p, JzU, D, *fixed[0]);
    REQUIRE(mv::hdot<Pk>(*fixed[0], JzU).z.real() == Catch::Approx(0.5).margin(50 * p));
}

TEST_CASE("Kramers gauge: the representative with J_z = +1/2 is found on trees", "[mv_kramers_gauge], [kramers_gauge_tree]") {
    SECTION("Hestenes packing") { check_gauge_trees<HPk>(); }
    SECTION("Biquaternion packing") { check_gauge_trees<BPk>(); }
}

} // namespace mv_kramers
