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

namespace mv_gauge {

using Alg = mv::Even13;
using Tree = FunctionTree<3, BQ>;
using RTree = FunctionTree<3, double>;
static constexpr std::array<unsigned, 3> g0k = {0b0011, 0b0101, 0b1001}; // gamma_01, gamma_02, gamma_03: alpha_k = LEFT multiplication

// minimal-coupling expectation  c sum_k <Psi| g0k (A_k Psi)>_0  =  c sum_k int A_k (Psi Psi^dagger)_{g0k}  (charge -1: h = h0 + c alpha.A)
static double coupling(double prec, Tree &psi, std::array<RTree *, 3> A, double c) {
    double e = 0.0;
    for (int k = 0; k < 3; k++) {
        Tree Ap(psi.getMRA()), gp(psi.getMRA());
        multiply_real(prec, Ap, *A[k], psi);
        perm_tree(Ap, gp, mv::left_mult<Alg>(g0k[k]));
        e += c * dot(psi, gp)[0];
    }
    return e;
}

static double gauss(const Coord<3> &r, double a) { return std::exp(-a * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2])); }

TEST_CASE("Gauge covariance: Psi -> Psi exp(-B chi) is a right multiplication; E is gauge invariant (1bq)", "[mv_gauge]") {
    using namespace std;
    const double prec = 1.0e-6, c = c_light, M = c * c;
    BoundingBox<3> box(-2, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(7);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    ABGVOperator<3> D(mra, 0.0, 0.0);
    RTree V(mra);
    project<3, double>(prec, V, [](const Coord<3> &r) { return -2.0 * gauss(r, 1.0); });
    Tree psi(mra);
    {
        AnalyticFunction<3, BQ> f([](const Coord<3> &r) {
            BQ m;
            double g = gauss(r, 1.0);
            const double a[8] = {1.0, 0.2, -0.3, 0.1, 0.5, -0.2, 0.15, 0.3};
            for (int i = 0; i < 8; i++) m[i] = (a[i] + 0.1 * (i + 1) * r[i % 3]) * g;
            return m;
        });
        project<3, BQ>(prec, psi, f);
    }
    constexpr auto Bperm = mv::right_mult<Alg>(0b0110, -1);

    RTree c0(mra), s0(mra), ax(mra), ay(mra), az(mra), zero(mra);
    auto chi = [](const Coord<3> &r) { return 0.5 * std::sin(2 * r[0]) * std::cos(2 * r[1]); };
    project<3, double>(prec, c0, [&](const Coord<3> &r) { return std::cos(chi(r)); });
    project<3, double>(prec, s0, [&](const Coord<3> &r) { return std::sin(chi(r)); });
    project<3, double>(prec, ax, [](const Coord<3> &r) { return std::cos(2 * r[0]) * std::cos(2 * r[1]); });
    project<3, double>(prec, ay, [](const Coord<3> &r) { return -std::sin(2 * r[0]) * std::sin(2 * r[1]); });
    project<3, double>(prec, az, [](const Coord<3> &) { return 1.0e-30; });
    project<3, double>(prec, zero, [](const Coord<3> &) { return 1.0e-30; });

    // Psi' = Psi cos(chi) - (Psi B) sin(chi)
    Tree pB(mra), t1(mra), t2(mra), psi2(mra);
    perm_tree(psi, pB, Bperm);
    multiply_real(prec, t1, c0, psi);
    multiply_real(prec, t2, s0, pB);
    lincomb<BQ>(prec, psi2, {{1.0, &t1}, {-1.0, &t2}});
    REQUIRE(psi2.getSquareNorm() == Catch::Approx(psi.getSquareNorm()).epsilon(1.0e-5)); // the phase is unitary

    const double e0 = energy_numer(prec, psi, V, D, M, c) + coupling(prec, psi, {&zero, &zero, &zero}, c);
    const double e1 = energy_numer(prec, psi2, V, D, M, c) + coupling(prec, psi2, {&ax, &ay, &az}, c);
    const double cp = c * 2.0; // size of the c alpha.p term
    WARN("S6 pure gauge: E(A=0, Psi) = " << e0 << "   E(A=grad chi, Psi e^{-B chi}) = " << e1 << "   diff = " << e1 - e0);
    REQUIRE(std::abs(e1 - e0) <= 1.0e-3);
    (void)cp;
    // a wrong sign of the phase (or of the coupling) must be visible
    const double e_wrong = energy_numer(prec, psi2, V, D, M, c) - coupling(prec, psi2, {&ax, &ay, &az}, c);
    REQUIRE(std::abs(e_wrong - e0) > 100 * std::abs(e1 - e0));
}

TEST_CASE("First-order Zeeman energy (B0/2) L, gauge-origin independent (analytic Dirac 1s, Z = 10)", "[mv_gauge]") {
    const double prec = 1.0e-5, c = c_light, Z = 10.0, B0 = 0.01;
    BoundingBox<3> box(-2, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(7);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    Dirac1s ref(Z, c);
    Tree psi(mra);
    { AnalyticFunction<3, BQ> f(ref); project<3, BQ>(prec, psi, f); }
    const double n2 = psi.getSquareNorm();
    const double expect = 0.5 * B0 * ref.L_expect();
    auto make = [&](RTree &t, std::function<double(const Coord<3> &)> fn) { project<3, double>(prec, t, fn); };
    RTree sx(mra), sy(mra), sz(mra), lx(mra), ly(mra), lz(mra), ox(mra), oy(mra), oz(mra);
    make(sx, [&](const Coord<3> &r) { return -0.5 * B0 * r[1]; }); make(sy, [&](const Coord<3> &r) { return 0.5 * B0 * r[0]; }); make(sz, [](const Coord<3> &) { return 1.0e-30; });
    make(lx, [](const Coord<3> &) { return 1.0e-30; }); make(ly, [&](const Coord<3> &r) { return B0 * r[0]; }); make(lz, [](const Coord<3> &) { return 1.0e-30; });
    make(ox, [&](const Coord<3> &r) { return -0.5 * B0 * r[1]; }); make(oy, [&](const Coord<3> &r) { return 0.5 * B0 * (r[0] - 1.0); }); make(oz, [](const Coord<3> &) { return 1.0e-30; });
    const double es = coupling(prec, psi, {&sx, &sy, &sz}, c) / n2;
    const double el = coupling(prec, psi, {&lx, &ly, &lz}, c) / n2;
    const double eo = coupling(prec, psi, {&ox, &oy, &oz}, c) / n2;
    WARN("S6 Zeeman: symmetric " << es << "  Landau " << el << "  shifted origin " << eo << "  (B0/2) L = " << expect);
    REQUIRE(es == Catch::Approx(expect).epsilon(1.0e-4));
    REQUIRE(el == Catch::Approx(expect).epsilon(1.0e-4)); // gauge A -> A + grad(B0 x y / 2)
    REQUIRE(eo == Catch::Approx(expect).epsilon(1.0e-4)); // origin shifted by (1,0,0): int j = 0
}

} // namespace mv_gauge
