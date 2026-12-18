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

#include "functions/AnalyticFunction.h"
#include "mv/Covariants.h"
#include "mv/Multivector.h"
#include "operators/ABGVOperator.h"
#include "operators/HelmholtzOperator.h"
#include "treebuilders/add.h"
#include "treebuilders/apply.h"
#include "treebuilders/grid.h"
#include "treebuilders/multiply.h"
#include "treebuilders/project.h"
#include "trees/FunctionTree.h"
#include "trees/FunctionTreeVector.h"
#include "trees/TreeIterator.h"

#include <cstdio>
#include <unistd.h>

using namespace mrcpp;
using BQ = mv::Biquaternion;
using QT = mv::Quaternion;

namespace mv_tree {

// smooth test channels: polynomial times Gaussian, different per channel
static double chan(int i, const Coord<3> &r) {
    double x = r[0], y = r[1], z = r[2];
    double g = std::exp(-1.0 * (x * x + y * y + z * z));
    switch (i % 4) {
        case 0: return (1.0 + 0.3 * x) * g;
        case 1: return (0.5 * y - 0.2 * z) * g;
        case 2: return (z + 0.1 * x * y) * g;
        default: return (0.7 - 0.4 * x * z) * g;
    }
}
static BQ field(double s, const Coord<3> &r) {
    BQ m;
    for (int i = 0; i < BQ::N; i++) m[i] = s * (1.0 + 0.1 * i) * chan(i, r);
    return m;
}

TEST_CASE("FunctionTree with multivector coefficients: projection, evaluation, norm", "[mv_tree]") {
    const double prec = 1.0e-6;
    const int k = 7;
    BoundingBox<3> box(-2, {-1, -1, -1}, {2, 2, 2}); // [-4,4]^3
    InterpolatingBasis basis(k);
    MultiResolutionAnalysis<3> mra_obj(box, basis, 25);
    MultiResolutionAnalysis<3> *mra = &mra_obj;

    SECTION("project a biquaternion-valued function and compare with scalar channels") {
        FunctionTree<3, BQ> tree(*mra);
        AnalyticFunction<3, BQ> f([](const Coord<3> &r) { return field(1.0, r); });
        project<3, BQ>(prec, tree, f);
        REQUIRE(tree.getNNodes() > 0);

        double sum_sq = 0.0;
        for (int i = 0; i < BQ::N; i++) {
            FunctionTree<3, double> sc(*mra);
            project<3, double>(prec, sc, [i](const Coord<3> &r) { return (1.0 + 0.1 * i) * chan(i, r); });
            sum_sq += sc.getSquareNorm();
            Coord<3> p{0.2, -0.3, 0.1};
            BQ v = tree.evalf(p);
            REQUIRE(v[i] == Catch::Approx(sc.evalf(p)).margin(10 * prec));
        }
        // adaptivity norm = sum of channel squares
        REQUIRE(tree.getSquareNorm() == Catch::Approx(sum_sq).epsilon(1.0e-3));
    }

    SECTION("pointwise geometric product of two multivector trees") {
        FunctionTree<3, BQ> a(*mra), b(*mra), ab(*mra);
        AnalyticFunction<3, BQ> fa([](const Coord<3> &r) { return field(1.0, r); });
        AnalyticFunction<3, BQ> fb([](const Coord<3> &r) { return field(-0.7, Coord<3>{r[1], r[2], r[0]}); });
        project<3, BQ>(prec, a, fa);
        project<3, BQ>(prec, b, fb);
        multiply<3, BQ>(prec, ab, BQ(1.0), a, b);
        for (Coord<3> p : {Coord<3>{0.2, -0.3, 0.1}, Coord<3>{-0.5, 0.4, 0.7}}) {
            BQ ref = field(1.0, p) * field(-0.7, Coord<3>{p[1], p[2], p[0]});
            BQ got = ab.evalf(p);
            for (int i = 0; i < BQ::N; i++) REQUIRE(got[i] == Catch::Approx(ref[i]).margin(1.0e-4));
        }
    }

    SECTION("addition and real Helmholtz operator act channel by channel") {
        const double mu = 0.7;
        FunctionTree<3, BQ> a(*mra), b(*mra), s(*mra), Ha(*mra);
        AnalyticFunction<3, BQ> fa([](const Coord<3> &r) { return field(1.0, r); });
        AnalyticFunction<3, BQ> fb([](const Coord<3> &r) { return field(2.0, r); });
        project<3, BQ>(prec, a, fa);
        project<3, BQ>(prec, b, fb);
        add<3, BQ>(prec, s, BQ(1.0), a, BQ(-0.5), b);
        Coord<3> p{0.3, 0.2, -0.4};
        BQ expect = field(1.0, p) - 0.5 * field(2.0, p);
        for (int i = 0; i < BQ::N; i++) REQUIRE(s.evalf(p)[i] == Catch::Approx(expect[i]).margin(10 * prec));

        HelmholtzOperator H(*mra, mu, prec);
        apply(prec, Ha, H, a);
        for (int i = 0; i < BQ::N; i += 3) {
            FunctionTree<3, double> sc(*mra), Hsc(*mra);
            project<3, double>(prec, sc, [i](const Coord<3> &r) { return (1.0 + 0.1 * i) * chan(i, r); });
            apply(prec, Hsc, H, sc);
            REQUIRE(Ha.evalf(p)[i] == Catch::Approx(Hsc.evalf(p)).margin(100 * prec));
        }
    }
}

TEST_CASE("FunctionTree with Quaternion (Pauli, 4 channels) coefficients", "[mv_tree],[mv_quat]") {
    const double prec = 1.0e-5;
    BoundingBox<3> box(-2, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(7);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    auto fld = [](double s, const Coord<3> &r) {
        QT m;
        for (int i = 0; i < QT::N; i++) m[i] = s * (1.0 + 0.1 * i) * chan(i, r);
        return m;
    };

    SECTION("Hermitian norm is the sum of channel squares (Cl(3,0): conj = reversion)") {
        QT q = fld(1.0, Coord<3>{0.3, 0.1, -0.2});
        double sum = 0.0;
        for (int i = 0; i < QT::N; i++) sum += q[i] * q[i];
        REQUIRE(mv::norm2(q) == Catch::Approx(sum).epsilon(1.0e-14));
        QT p = mv::conj(q) * q;
        REQUIRE(p[0] == Catch::Approx(sum).epsilon(1.0e-14));
        for (int i = 1; i < QT::N; i++) REQUIRE(p[i] == Catch::Approx(0.0).margin(1.0e-14));
    }

    SECTION("project, geometric product, Helmholtz and derivative") {
        FunctionTree<3, QT> a(mra), b(mra), ab(mra), Ha(mra), da(mra);
        AnalyticFunction<3, QT> fa([&](const Coord<3> &r) { return fld(1.0, r); });
        AnalyticFunction<3, QT> fb([&](const Coord<3> &r) { return fld(-0.7, Coord<3>{r[1], r[2], r[0]}); });
        project<3, QT>(prec, a, fa);
        project<3, QT>(prec, b, fb);
        Coord<3> p{0.2, -0.3, 0.1};
        for (int i = 0; i < QT::N; i++) REQUIRE(a.evalf(p)[i] == Catch::Approx(fld(1.0, p)[i]).margin(10 * prec));

        multiply<3, QT>(prec, ab, QT(1.0), a, b);
        QT ref = fld(1.0, p) * fld(-0.7, Coord<3>{p[1], p[2], p[0]});
        for (int i = 0; i < QT::N; i++) REQUIRE(ab.evalf(p)[i] == Catch::Approx(ref[i]).margin(1.0e-4));

        HelmholtzOperator H(mra, 0.7, prec);
        apply(prec, Ha, H, a);
        FunctionTree<3, double> sc(mra), Hsc(mra);
        project<3, double>(prec, sc, [&](const Coord<3> &r) { return fld(1.0, r)[2]; });
        apply(prec, Hsc, H, sc);
        REQUIRE(Ha.evalf(p)[2] == Catch::Approx(Hsc.evalf(p)).margin(100 * prec));

        ABGVOperator<3> D(mra, 0.0, 0.0);
        apply(da, D, a, 0);
        FunctionTree<3, double> dsc(mra);
        apply(dsc, D, sc, 0);
        REQUIRE(da.evalf(p)[2] == Catch::Approx(dsc.evalf(p)).margin(1.0e-6));
    }
}

TEST_CASE("Real-tree product, real-coefficient shortcuts and non-zeroed allocation", "[mv_tree],[mv_real]") {
    const double prec = 1.0e-5;
    BoundingBox<3> box(-2, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(7);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    auto fld = [](double s, const Coord<3> &r) {
        QT m;
        for (int i = 0; i < QT::N; i++) m[i] = s * (1.0 + 0.1 * i) * chan(i, r);
        return m;
    };
    auto pot = [](const Coord<3> &r) { return std::exp(-(r[0] * r[0] + 2.0 * r[1] * r[1] + r[2] * r[2])); };
    FunctionTree<3, QT> a(mra), full(mra), mixed(mra), sum(mra), scaled(mra);
    FunctionTree<3, double> V(mra);
    AnalyticFunction<3, QT> fa([&](const Coord<3> &r) { return fld(1.0, r); });
    project<3, QT>(prec, a, fa);
    project<3, double>(prec, V, pot);
    Coord<3> p{0.2, -0.3, 0.1};

    SECTION("multiply_real equals the exact product") {
        multiply_real<3, QT>(prec, mixed, V, a);
        QT ref = fld(1.0, p) * pot(p);
        for (int i = 0; i < QT::N; i++) REQUIRE(mixed.evalf(p)[i] == Catch::Approx(ref[i]).margin(1.0e-4));
    }
    SECTION("multiply_real equals the geometric product with a scalar-only multivector tree") {
        FunctionTree<3, QT> Vq(mra);
        AnalyticFunction<3, QT> fv([&](const Coord<3> &r) { return QT(pot(r)); });
        project<3, QT>(prec, Vq, fv);
        multiply<3, QT>(prec, full, QT(1.0), Vq, a);
        multiply_real<3, QT>(prec, mixed, V, a);
        for (int i = 0; i < QT::N; i++) REQUIRE(mixed.evalf(p)[i] == Catch::Approx(full.evalf(p)[i]).margin(1.0e-5));
    }
    SECTION("real coefficients in add and rescale") {
        FunctionTreeVector<3, QT> terms;
        terms.push_back({QT(2.0), &a});
        terms.push_back({QT(-0.5), &a});
        add(prec, sum, terms);
        for (int i = 0; i < QT::N; i++) REQUIRE(sum.evalf(p)[i] == Catch::Approx(1.5 * a.evalf(p)[i]).margin(1.0e-6));
        copy_grid(scaled, a);
        copy_func(scaled, a);
        scaled.rescale(QT(3.0));
        for (int i = 0; i < QT::N; i++) REQUIRE(scaled.evalf(p)[i] == Catch::Approx(3.0 * a.evalf(p)[i]).margin(1.0e-6));
        // a non-scalar coefficient must still be a true geometric product
        QT q;
        q[1] = 1.0; // a unit bivector: q*q = -1
        copy_func(scaled, a);
        scaled.rescale(q);
        scaled.rescale(q);
        for (int i = 0; i < QT::N; i++) REQUIRE(scaled.evalf(p)[i] == Catch::Approx(-a.evalf(p)[i]).margin(1.0e-6));
    }
}

TEST_CASE("saveTree and loadTree of a Biquaternion tree are an exact round trip", "[mv_tree], [mv_tree_saveload]") {
    std::unique_ptr<MultiResolutionAnalysis<3>> mra(hs_fix::make_mra());
    hs_fix::RandSpinor rs(23);
    FunctionTree<3, BQ> a(*mra);
    {
        AnalyticFunction<3, BQ> f(rs);
        project<3, BQ>(hs_fix::prec, a, f);
    }
    const std::string file = "mv_tree_saveload_" + std::to_string(static_cast<long>(::getpid())) + ".tree";
    a.saveTree(file);
    FunctionTree<3, BQ> b(*mra);
    b.loadTree(file);
    std::remove(file.c_str());
    b.mwTransform(BottomUp); // idempotent for a compressed tree
    b.calcSquareNorm();

    SECTION("same nodes and identical coefficients") {
        REQUIRE(b.getNNodes() == a.getNNodes());
        REQUIRE(b.getSquareNorm() == Catch::Approx(a.getSquareNorm()).epsilon(1.0e-14));
        TreeIterator<3, BQ> it(a);
        it.setReturnGenNodes(false);
        int compared = 0;
        while (it.next()) {
            MWNode<3, BQ> &na = it.getNode();
            if (not na.hasCoefs()) continue;
            MWNode<3, BQ> *nb = b.findNode(na.getNodeIndex());
            REQUIRE(nb != nullptr);
            REQUIRE(nb->hasCoefs());
            REQUIRE(nb->getNCoefs() == na.getNCoefs());
            for (int j = 0; j < na.getNCoefs(); j++) REQUIRE(nb->getCoefs()[j] == na.getCoefs()[j]); // exact
            compared++;
        }
        REQUIRE(compared > 0);
    }
    SECTION("identical covariants") {
        FunctionTree<3, BQ> ca(*mra), cb(*mra), d(*mra);
        mv::covariants<mv::DiracSetA<>>(hs_fix::prec, ca, a);
        mv::covariants<mv::DiracSetA<>>(hs_fix::prec, cb, b);
        REQUIRE(cb.getNNodes() == ca.getNNodes());
        add(hs_fix::prec * 0.01, d, BQ(1.0), ca, BQ(-1.0), cb);
        REQUIRE(std::sqrt(d.getSquareNorm()) <= 1.0e-12 * std::sqrt(ca.getSquareNorm()));
    }
}

} // namespace mv_tree
