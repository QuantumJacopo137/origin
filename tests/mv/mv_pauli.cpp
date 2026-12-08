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

namespace mv_pauli {

using Alg = mv::Even30;
using Tree = FunctionTree<3, QT>;
// Pauli matrices as left multiplications: e_x = -e12, e_y = -e13, e_z = -e23 (e_x = k, e_y = j, e_z = -i)
static constexpr std::array<mv::SignedPerm<4>, 3> Eperm = {mv::left_mult<Alg>(0b011, -1), mv::left_mult<Alg>(0b101, -1), mv::left_mult<Alg>(0b110, -1)};

static double gauss(const Coord<3> &r, double a) { return std::exp(-a * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2])); }

// D q = sum_a e_a d_a q   (the Pauli sigma.p of a spinor packed as a quaternion, left action only)
static void apply_D(double prec, Tree &out, Tree &q, ABGVOperator<3> &D) {
    std::vector<std::unique_ptr<Tree>> keep;
    std::vector<std::pair<double, Tree *>> terms;
    for (int a = 0; a < 3; a++) {
        Tree dq(q.getMRA());
        apply(dq, D, q, a);
        keep.push_back(std::make_unique<Tree>(q.getMRA()));
        perm_tree(dq, *keep.back(), Eperm[a]);
        terms.push_back({1.0, keep.back().get()});
    }
    lincomb<QT>(prec, out, terms);
}

TEST_CASE("[pi,V] q = -(e.grad V) q: SWORD commutator as one quaternion product", "[mv_pauli]") {
    const double prec = 1.0e-5;
    BoundingBox<3> box(-2, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(7);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    ABGVOperator<3> D(mra, 0.0, 0.0);
    Tree q(mra), A(mra);
    FunctionTree<3, double> V(mra);
    project<3, double>(prec, V, [](const Coord<3> &r) { return -2.0 * gauss(r, 1.0); });
    { AnalyticFunction<3, QT> f([](const Coord<3> &r) { QT m; double g = gauss(r, 0.5); m[0] = g; m[3] = 0.5 * r[0] * g; m[2] = 0.3 * r[1] * g; return m; }); project<3, QT>(prec, q, f); }
    // A = e.grad V, grad V = 4 x e^{-r^2}: e_a = -e_(blade), so A[1] = -4 x g, A[2] = -4 y g, A[3] = -4 z g
    { AnalyticFunction<3, QT> f([](const Coord<3> &r) { QT m; double g = gauss(r, 1.0); m[1] = -4.0 * r[0] * g; m[2] = -4.0 * r[1] * g; m[3] = -4.0 * r[2] * g; return m; }); project<3, QT>(prec, A, f); }

    // left side: pi = -D, [pi,V] q = -D(V q) + V D q
    Tree Vq(mra), DVq(mra), Dq(mra), VDq(mra), lhs(mra), rhs(mra), diff(mra);
    multiply_real(prec, Vq, V, q);
    apply_D(prec, DVq, Vq, D);
    apply_D(prec, Dq, q, D);
    multiply_real(prec, VDq, V, Dq);
    lincomb<QT>(prec, lhs, {{-1.0, &DVq}, {1.0, &VDq}});
    multiply<3, QT>(prec, rhs, QT(-1.0), A, q); // -A q: ONE quaternion product
    lincomb<QT>(prec, diff, {{1.0, &lhs}, {-1.0, &rhs}});
    const double rel = std::sqrt(diff.getSquareNorm() / rhs.getSquareNorm());
    WARN("S4A [pi,V]q = -Aq : |lhs-rhs|/|rhs| = " << rel << "  (prec " << prec << ")");
    REQUIRE(rel <= 50 * prec);
    // sign gate: the opposite sign must NOT agree
    Tree wrong(mra);
    lincomb<QT>(prec, wrong, {{1.0, &lhs}, {1.0, &rhs}});
    REQUIRE(std::sqrt(wrong.getSquareNorm() / rhs.getSquareNorm()) > 1.0);
}

// <sigma.L> from the quaternion packing: sigma.L q = sum_c e_c (r x d)_c q (left action)
static double sigma_L(double prec, Tree &q, ABGVOperator<3> &D, std::array<FunctionTree<3, double> *, 3> X) {
    auto &mra = q.getMRA();
    Tree dq[3] = {Tree(mra), Tree(mra), Tree(mra)};
    for (int b = 0; b < 3; b++) apply(dq[b], D, q, b);
    std::vector<std::unique_ptr<Tree>> keep;
    std::vector<std::pair<double, Tree *>> terms;
    for (int cc = 0; cc < 3; cc++) {
        int a = (cc + 1) % 3, b = (cc + 2) % 3; // (r x d)_c = x_a d_b - x_b d_a
        for (int sgn : {1, -1}) {
            int aa = sgn == 1 ? a : b, bb = sgn == 1 ? b : a;
            Tree xd(mra);
            multiply_real(prec, xd, *X[aa], dq[bb]);
            keep.push_back(std::make_unique<Tree>(mra));
            perm_tree(xd, *keep.back(), Eperm[cc]);
            terms.push_back({static_cast<double>(sgn), keep.back().get()});
        }
    }
    Tree Oq(mra);
    lincomb<QT>(prec, Oq, terms);
    return dot(q, Oq)[0] / dot(q, q)[0];
}

TEST_CASE("Spin-orbit in the quaternion packing: <sigma.L> = +1 (j=3/2) and -2 (j=1/2), splitting 3 w^2/(4 c^2)", "[mv_pauli]") {
    const double prec = 1.0e-5, c = c_light, w = 1.0;
    BoundingBox<3> box(-2, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(7);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    ABGVOperator<3> D(mra, 0.0, 0.0);
    FunctionTree<3, double> X(mra), Y(mra), Z(mra);
    project<3, double>(prec, X, [](const Coord<3> &r) { return r[0]; });
    project<3, double>(prec, Y, [](const Coord<3> &r) { return r[1]; });
    project<3, double>(prec, Z, [](const Coord<3> &r) { return r[2]; });
    Tree q32(mra), q12(mra);
    { AnalyticFunction<3, QT> f([](const Coord<3> &r) { QT m; double g = gauss(r, 0.5); m[0] = r[0] * g; m[3] = r[1] * g; return m; }); project<3, QT>(prec, q32, f); }   // (x + y i) e^{-r^2/2}
    { AnalyticFunction<3, QT> f([](const Coord<3> &r) { QT m; double g = gauss(r, 0.5); m[0] = r[2] * g; m[2] = -r[0] * g; m[1] = r[1] * g; return m; }); project<3, QT>(prec, q12, f); }
    // q12 = (z + x j - y k) g with j = -e13, k = -e12: channels 0: z, e13: -x, e12: +y
    const double s32 = sigma_L(prec, q32, D, {&X, &Y, &Z});
    const double s12 = sigma_L(prec, q12, D, {&X, &Y, &Z});
    WARN("S4B <sigma.L>: j=3/2 " << s32 << " (ref +1)   j=1/2 " << s12 << " (ref -2)   splitting of E_SO = " << (w * w / (4 * c * c)) * (s32 - s12) << " Ha (ref " << 3.0 * w * w / (4 * c * c) << ")");
    REQUIRE(s32 == Catch::Approx(1.0).margin(50 * prec));
    REQUIRE(s12 == Catch::Approx(-2.0).margin(50 * prec));
}

} // namespace mv_pauli
