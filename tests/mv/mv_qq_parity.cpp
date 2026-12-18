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

// 2q kernels, old against new (src/mv/QuatPairKernels.h): the old way (permuted tree copies, add(), multiply()) as in benchmarks/mv/b_qq_*.cpp,
// the new way (perm_add, dot_density_qq / pair_density_qq, apply_dirac_qq) on the same input trees.
// Pass rule: point formulas 1e-14; trees: relative L2 difference below 10 prec (the two ways build their grids differently, so identical
// coefficients are only expected where the grids coincide; the plan's 1e-12 holds for the point formulas and for the permutations on a common grid).
#include "catch2/catch_all.hpp"

#include "factory_functions.h"
#include "hestenes_fixtures.h"
#include "mv/QuatPairKernels.h"
#include "operators/ABGVOperator.h"

#include <random>

using namespace mv_test;
namespace mvn = mrcpp::mv;

namespace mv_qq_parity {

using Tree = FunctionTree<3, QT>;
using hs_fix::make_mra;
using hs_fix::prec;

/// Smooth random quaternion field: every channel a Gaussian with its own centre, width and amplitude
struct RandQuat {
    std::array<double, 4> amp, a;
    std::array<std::array<double, 3>, 4> ctr;
    explicit RandQuat(unsigned seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> u(-1.0, 1.0);
        for (int ch = 0; ch < 4; ch++) {
            amp[ch] = u(rng);
            a[ch] = 0.8 + 0.6 * std::abs(u(rng));
            for (int d = 0; d < 3; d++) ctr[ch][d] = 0.4 * u(rng);
        }
    }
    QT operator()(const Coord<3> &r) const {
        QT x;
        for (int ch = 0; ch < 4; ch++) {
            double r2 = 0.0;
            for (int d = 0; d < 3; d++) r2 += (r[d] - ctr[ch][d]) * (r[d] - ctr[ch][d]);
            x[ch] = amp[ch] * std::exp(-a[ch] * r2);
        }
        return x;
    }
};

static void project_into(Tree &t, const RandQuat &f) {
    AnalyticFunction<3, QT> fn(f);
    project<3, QT>(prec, t, fn);
}

/// relative L2 difference of two trees of the same type
template <class T> static double rel_diff(FunctionTree<3, T> &a, FunctionTree<3, T> &b) {
    FunctionTree<3, T> d(a.getMRA());
    add(prec * 0.01, d, T(1.0), a, T(-1.0), b);
    return std::sqrt(d.getSquareNorm() / a.getSquareNorm());
}

// ---- old kernels (copies of the 2q drivers) ----
static void old_lincomb(Tree &out, const std::vector<std::pair<double, Tree *>> &terms) {
    FunctionTreeVector<3, QT> v;
    for (auto &t : terms) v.push_back({QT(t.first), t.second});
    add(prec, out, v);
}
static void old_apply_row(Tree &out, double a, Tree &g, double c, std::array<std::unique_ptr<Tree>, 3> &dh) {
    std::vector<std::unique_ptr<Tree>> keep;
    std::vector<std::pair<double, Tree *>> terms = {{a, &g}};
    for (int k = 0; k < 3; k++) {
        keep.push_back(std::make_unique<Tree>(g.getMRA()));
        perm_tree(*dh[k], *keep.back(), mvn::qq_dirac_perm(k));
        terms.push_back({c, keep.back().get()});
    }
    old_lincomb(out, terms);
}

TEST_CASE("2q kernels: point formulas of the new densities", "[mv_qq_parity], [qq_points]") {
    std::mt19937 rng(31);
    std::normal_distribution<double> d(0.0, 1.0);
    auto rnd = [&] { QT q; for (int i = 0; i < 4; i++) q[i] = d(rng); return q; };
    for (int n = 0; n < 50; n++) {
        const QT l1 = rnd(), s1 = rnd(), l2 = rnd(), s2 = rnd();
        // dot density: scalar part of conj(L1) L2 + conj(S1) S2 is the channel sum
        const QT pr = mvn::conj(l1) * l2 + mvn::conj(s1) * s2;
        double dd = 0.0;
        for (int ch = 0; ch < 4; ch++) dd += l1[ch] * l2[ch] + s1[ch] * s2[ch];
        REQUIRE(pr[0] == Catch::Approx(dd).margin(1.0e-14));
        // the conj map used for lazy conjugation is the quaternion conjugate
        QT cq;
        for (int ch = 0; ch < 4; ch++) cq[mvn::qq_conj_perm.idx[ch]] += mvn::qq_conj_perm.sign[ch] * l1[ch];
        for (int ch = 0; ch < 4; ch++) REQUIRE(cq[ch] == mvn::conj(l1)[ch]);
    }
}

TEST_CASE("2q kernels: lazy permutations, densities and the fused Dirac operator agree with the old path", "[mv_qq_parity], [qq_trees]") {
    std::unique_ptr<MultiResolutionAnalysis<3>> mra(make_mra());
    const RandQuat fl1(1), fs1(2), fl2(3), fs2(4);
    Tree L1(*mra), S1(*mra), L2(*mra), S2(*mra);
    project_into(L1, fl1);
    project_into(S1, fs1);
    project_into(L2, fl2);
    project_into(S2, fs2);

    SECTION("perm_add against permuted copy + add") {
        Tree oldT(*mra), t(*mra);
        perm_tree(L1, t, mvn::qq_dirac_perm(2));
        old_lincomb(oldT, {{0.7, &t}, {-1.3, &L2}});
        Tree newT(*mra);
        mvn::perm_add<QT>(prec, newT, {{0.7, mvn::qq_dirac_perm(2), &L1}, {-1.3, mvn::qq_id_perm, &L2}});
        REQUIRE(rel_diff(oldT, newT) <= 10 * prec);
    }
    SECTION("dot density: conj-copy, two products, one add against dot_density_qq") {
        Tree dL(*mra), dS(*mra), XL(*mra), XS(*mra), oldX(*mra);
        perm_tree(L1, dL, mvn::qq_conj_perm);
        perm_tree(S1, dS, mvn::qq_conj_perm);
        multiply(prec, XL, QT(1.0), dL, L2);
        multiply(prec, XS, QT(1.0), dS, S2);
        old_lincomb(oldX, {{1.0, &XL}, {1.0, &XS}});
        FunctionTree<3, double> n(*mra);
        mvn::dot_density_qq(prec, n, L1, S1, L2, S2);
        // scalar channel of the old quaternion density against the new real tree
        std::mt19937 rng(9);
        std::uniform_real_distribution<double> u(-1.5, 1.5);
        double mx = 0.0, err = 0.0;
        for (int i = 0; i < 100; i++) {
            const Coord<3> r{u(rng), u(rng), u(rng)};
            mx = std::max(mx, std::abs(n.evalf(r)));
            err = std::max(err, std::abs(oldX.evalf(r)[0] - n.evalf(r)));
        }
        REQUIRE(err <= 10 * prec * mx);
    }
    SECTION("pair density: full quaternion product, old against new") {
        Tree dL(*mra), dS(*mra), XL(*mra), XS(*mra), oldX(*mra), newX(*mra);
        perm_tree(L1, dL, mvn::qq_conj_perm);
        perm_tree(S1, dS, mvn::qq_conj_perm);
        multiply(prec, XL, QT(1.0), dL, L2);
        multiply(prec, XS, QT(1.0), dS, S2);
        old_lincomb(oldX, {{1.0, &XL}, {1.0, &XS}});
        mvn::pair_density_qq(prec, newX, L1, S1, L2, S2);
        REQUIRE(rel_diff(oldX, newX) <= 10 * prec);
    }
    SECTION("fused Dirac operator: two rows of apply_row against apply_dirac_qq") {
        ABGVOperator<3> D(*mra, 0.0, 0.0);
        const double M0 = 1.3, shift = -0.4, c = 2.1, a = 0.6;
        std::array<std::unique_ptr<Tree>, 3> dL, dS;
        for (int k = 0; k < 3; k++) {
            dL[k] = std::make_unique<Tree>(*mra);
            dS[k] = std::make_unique<Tree>(*mra);
            apply(*dL[k], D, L1, k);
            apply(*dS[k], D, S1, k);
        }
        Tree oldL(*mra), oldS(*mra);
        old_apply_row(oldL, M0 + shift, L1, c, dS);
        old_apply_row(oldS, shift - M0, S1, c, dL);
        oldL.rescale(QT(a));
        oldS.rescale(QT(a));
        Tree newL(*mra), newS(*mra);
        mvn::apply_dirac_qq(newL, newS, D, L1, S1, M0, shift, c, a);
        REQUIRE(rel_diff(oldL, newL) <= 10 * prec);
        REQUIRE(rel_diff(oldS, newS) <= 10 * prec);
    }
}

} // namespace mv_qq_parity
