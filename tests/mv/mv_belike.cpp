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
#include "operators/PoissonOperator.h"

using namespace mv_test;

namespace mv_belike {

using Alg = mv::Even30;
using QTree = FunctionTree<3, QT>;
using RTree = FunctionTree<3, double>;

// First Be-like exchange check (4 electrons = 2 Kramers pairs, 1s^2 2s^2), no SCF: hydrogenic orbitals of charge Z in the non-relativistic limit
// (small component 0), stored as scalar quaternions. Closed-shell Fock pieces for orbital u:  J u = 2 sum_j C[rho_j] u,  K u = sum_j Q_j C[Q_j^dagger u]
// (one quaternion product per pair covers both Kramers members, see mv_kramers). Closed forms (hydrogenic, in Z):
//   (1s1s|1s1s) = 5Z/8   (1s1s|2s2s) = 17Z/81   (1s2s|2s1s) = 16Z/729   (2s2s|2s2s) = 77Z/512
static const double Zc = 4.0;

static double phi1(const Coord<3> &r) {
    const double rr = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    return std::sqrt(Zc * Zc * Zc / M_PI) * std::exp(-Zc * rr);
}
static double phi2(const Coord<3> &r) {
    const double rr = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    return 2.0 * std::pow(Zc / 2.0, 1.5) * (1.0 - Zc * rr / 2.0) * std::exp(-Zc * rr / 2.0) / std::sqrt(4.0 * M_PI);
}

// out = in * (1 + i + j + k)/2 : a unit quaternion on the right = a rotation inside the Kramers pair (spin direction change), pair space unchanged
static void rot_unit(double prec, QTree &in, QTree &out) {
    QTree r1(in.getMRA()), r2(in.getMRA()), r3(in.getMRA());
    perm_tree(in, r1, mv::right_mult<Alg>(0b110));
    perm_tree(in, r2, mv::right_mult<Alg>(0b101, -1));
    perm_tree(in, r3, mv::right_mult<Alg>(0b011, -1));
    lincomb<QT>(prec, out, {{0.5, &in}, {0.5, &r1}, {0.5, &r2}, {0.5, &r3}});
}

struct Pair {
    QTree q, qd; // orbital and its Hermitian conjugate
    Pair(const MultiResolutionAnalysis<3> &mra) : q(mra), qd(mra) {}
};

// K u = sum_j Q_j C[Q_j^dagger u]
static void exchange(double prec, PoissonOperator &P, std::vector<Pair *> &occ, QTree &u, QTree &out) {
    std::vector<std::unique_ptr<QTree>> keep;
    std::vector<std::pair<double, QTree *>> terms;
    for (Pair *p : occ) {
        QTree X(u.getMRA()), CX(u.getMRA());
        multiply<3, QT>(prec, X, QT(1.0), p->qd, u);
        apply(prec, CX, P, X);
        keep.push_back(std::make_unique<QTree>(u.getMRA()));
        multiply<3, QT>(prec, *keep.back(), QT(1.0), p->q, CX);
        terms.push_back({1.0, keep.back().get()});
    }
    lincomb<QT>(prec, out, terms);
}

// (ab|cd) = int a b C[c d] for real trees: independent of the quaternion machinery
static double eri(double prec, PoissonOperator &P, RTree &a, RTree &b, RTree &c, RTree &d) {
    RTree ab(a.getMRA()), cd(a.getMRA()), Ccd(a.getMRA());
    multiply<3, double>(prec, ab, 1.0, a, b);
    multiply<3, double>(prec, cd, 1.0, c, d);
    apply(prec, Ccd, P, cd);
    return dot(ab, Ccd);
}

static void run(double prec) {
    BoundingBox<3> box(-3, {-1, -1, -1}, {2, 2, 2}); // [-8,8]^3
    InterpolatingBasis basis(7);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    PoissonOperator P(mra, prec);

    Pair p1(mra), p2(mra);
    { AnalyticFunction<3, QT> f([](const Coord<3> &r) { return QT(phi1(r)); }); project<3, QT>(prec, p1.q, f); }
    { AnalyticFunction<3, QT> f([](const Coord<3> &r) { return QT(phi2(r)); }); project<3, QT>(prec, p2.q, f); }
    REQUIRE(p1.q.getSquareNorm() == Catch::Approx(1.0).margin(20 * prec));
    REQUIRE(p2.q.getSquareNorm() == Catch::Approx(1.0).margin(20 * prec));
    perm_tree(p1.q, p1.qd, conj_perm<QT>());
    perm_tree(p2.q, p2.qd, conj_perm<QT>());
    // orthogonality 1s | 2s
    REQUIRE(std::abs(dot(p1.q, p2.q)[0]) <= 50 * prec);

    std::vector<Pair *> occ = {&p1, &p2};
    QTree K1(mra), K2(mra);
    exchange(prec, P, occ, p1.q, K1);
    exchange(prec, P, occ, p2.q, K2);

    const double k11 = dot(p1.q, K1)[0], k22 = dot(p2.q, K2)[0], k21 = dot(p2.q, K1)[0], k12 = dot(p1.q, K2)[0];
    const double J11 = 5 * Zc / 8, J12 = 17 * Zc / 81, K12 = 16 * Zc / 729, J22 = 77 * Zc / 512;
    // <1|K|1> = (11|11) + (12|21),  <2|K|2> = (12|21) + (22|22)
    WARN("Be-like exchange prec=" << prec << "  <1s|K|1s> " << k11 << " (exact " << J11 + K12 << ")   <2s|K|2s> " << k22 << " (exact " << K12 + J22 << ")   <2s|K|1s> " << k21 << "  <1s|K|2s> " << k12);
    REQUIRE(k11 == Catch::Approx(J11 + K12).epsilon(20 * prec));
    REQUIRE(k22 == Catch::Approx(K12 + J22).epsilon(20 * prec));
    REQUIRE(k21 == Catch::Approx(k12).margin(50 * prec)); // the exchange operator is Hermitian

    // off-diagonal element against the real-tree route: <2s|K|1s> = (21|11)+(22|21)... sum_j (2j|j1)
    RTree a1(mra), a2(mra);
    project<3, double>(prec, a1, [](const Coord<3> &r) { return phi1(r); });
    project<3, double>(prec, a2, [](const Coord<3> &r) { return phi2(r); });
    const double ref21 = eri(prec, P, a2, a1, a1, a1) + eri(prec, P, a2, a2, a2, a1);
    WARN("   <2s|K|1s> real-tree route " << ref21 << "  difference " << k21 - ref21);
    REQUIRE(k21 == Catch::Approx(ref21).margin(50 * prec));
    // diagonal (12|21) through the real route
    REQUIRE(eri(prec, P, a1, a2, a2, a1) == Catch::Approx(K12).epsilon(20 * prec));

    // closed-shell invariance: rotate the whole 2s pair by a unit quaternion on the right (spin direction change): K is unchanged
    Pair p2r(mra);
    rot_unit(prec, p2.q, p2r.q);
    perm_tree(p2r.q, p2r.qd, conj_perm<QT>());
    std::vector<Pair *> occr = {&p1, &p2r};
    QTree K1r(mra);
    exchange(prec, P, occr, p1.q, K1r);
    const double k11r = dot(p1.q, K1r)[0];
    WARN("   after rotating the 2s pair by a unit quaternion: <1s|K|1s> " << k11r << " (before " << k11 << ")");
    REQUIRE(k11r == Catch::Approx(k11).epsilon(20 * prec));

    // total HF-type energy of the hydrogenic determinant: 2 sum h_i + J11 + J22 + 4 J12 - 2 K12, with h_i = e_i + <i|(-Z/r) ... > known: sum(eps) = -Z^2/2 - Z^2/8
    // here only the two-electron part is tested through the exchange operator: sum_ij (2J_ij - K_ij) where the K part is measured
    const double Ex = k11 + k22; // sum_i <i|K|i> = K11 + 2 K12 + K22
    REQUIRE(Ex == Catch::Approx(J11 + 2 * K12 + J22).epsilon(20 * prec));
}

TEST_CASE("Be-like closed-shell exchange from quaternion products: hydrogenic 1s and 2s, Z = 4", "[mv_belike]") { run(1.0e-5); }

} // namespace mv_belike
