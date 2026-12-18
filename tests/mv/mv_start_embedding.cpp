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

// The common start guess and its embedding into the five stored forms (4T-4c and CF-4c: four complex trees; 2q: (L, S) quaternion trees;
// 1B and 1H: one biquaternion tree). Tag [mv_start_embedding].
#include "catch2/catch_all.hpp"

#include "StartGuess.h"
#include "factory_functions.h"
#include "hestenes_fixtures.h"
#include "mv/DiracCalculator.h"
#include "mv/KramersLinAlg.h"
#include "mv/QuatPairKernels.h"
#include "mv/biquat.h"
#include "operators/ABGVOperator.h"
#include "packing_ref4c.h"

#include <random>

using namespace mv_test;
namespace mvn = mrcpp::mv;
namespace bn = mrcpp::bench;
using HPk = mvn::hestenes::HestenesPacking;
using BPk = mvn::biquat::BiquatPacking;

namespace mv_start_embedding {

using Cx = std::complex<double>;
using CTree = FunctionTree<3, ComplexDouble>;
using hs_fix::make_mra;

struct SysCase {
    const char *name;
    double Z;
};
static const std::vector<SysCase> systems = {{"hlike", 1.0}, {"helike", 2.0}, {"belike", 4.0}, {"lih", 3.0}, {"hgh", 80.0}, {"hgh1e", 80.0}};

static double col_dist(const bn::Spinor4 &a, const bn::Spinor4 &b) {
    double s = 0.0;
    for (int i = 0; i < 4; i++) s = std::max(s, std::abs(a[i] - b[i]));
    return s;
}
static double col_norm2(const bn::Spinor4 &a) {
    double s = 0.0;
    for (int i = 0; i < 4; i++) s += std::norm(a[i]);
    return s;
}

TEST_CASE("Start guess embedding: point level, all systems and all representations", "[mv_start_embedding], [embedding_points]") {
    std::mt19937 rng(8123);
    std::uniform_real_distribution<double> u(-2.0, 2.0);
    for (const SysCase &sc : systems) {
        DYNAMIC_SECTION(sc.name) {
            const bn::System sys = bn::make_system(sc.name, sc.Z);
            for (int a = 0; a < sys.N; a++) {
                for (int n = 0; n < 200; n++) {
                    const Coord<3> r{u(rng), u(rng), u(rng) + (n % 2 ? sys.zH : 0.0)};
                    const bn::Spinor4 psi = bn::start_guess(sys, a, r);
                    const double n2 = col_norm2(psi);
                    // (1) round trips of the embeddings
                    REQUIRE(col_dist(bn::unembed_2q(bn::embed_2q(psi)), psi) < 1.0e-13 * (1.0 + std::sqrt(n2)));
                    REQUIRE(col_dist(bn::unembed_biquaternion<HPk>(bn::embed_biquaternion<HPk>(psi)), psi) < 1.0e-13 * (1.0 + std::sqrt(n2)));
                    REQUIRE(col_dist(bn::unembed_biquaternion<BPk>(bn::embed_biquaternion<BPk>(psi)), psi) < 1.0e-13 * (1.0 + std::sqrt(n2)));
                    // (2) the density psi^dagger psi is the sum of the squared channels in every form
                    const BQ xh = bn::embed_biquaternion<HPk>(psi), xb = bn::embed_biquaternion<BPk>(psi);
                    const bn::QQ q = bn::embed_2q(psi);
                    double n2q = 0.0;
                    for (int ch = 0; ch < 4; ch++) n2q += q.L[ch] * q.L[ch] + q.S[ch] * q.S[ch];
                    REQUIRE(mvn::hestenes::g(xh, xh) == Catch::Approx(n2).margin(1.0e-13));
                    REQUIRE(mvn::hestenes::g(xb, xb) == Catch::Approx(n2).margin(1.0e-13));
                    REQUIRE(n2q == Catch::Approx(n2).margin(1.0e-13));
                    // (3) Kramers partner: T of the packings is the 4c operator diag(i s2, i s2) K (ref4c::T4); the 4c driver builds (-phi1*, phi0*, -phi3*, phi2*) = -T4
                    const ref4c::Col col{psi[0], psi[1], psi[2], psi[3]};
                    const ref4c::Col t4 = ref4c::T4(col);
                    const bn::Spinor4 th = bn::unembed_biquaternion<HPk>(mvn::hestenes::apply_perm(HPk::T_perm, xh));
                    const bn::Spinor4 tb = bn::unembed_biquaternion<BPk>(mvn::hestenes::apply_perm(BPk::T_perm, xb));
                    for (int i = 0; i < 4; i++) {
                        REQUIRE(std::abs(th[i] - t4[i]) < 1.0e-13 * (1.0 + std::sqrt(n2)));
                        REQUIRE(std::abs(tb[i] - t4[i]) < 1.0e-13 * (1.0 + std::sqrt(n2)));
                        REQUIRE(std::abs(bn::kramers_partner(psi)[i] + t4[i]) < 1.0e-13 * (1.0 + std::sqrt(n2)));
                    }
                }
            }
        }
    }
}

static double sup_norm_sq(const std::vector<std::pair<Coord<3>, bn::Spinor4>> &v) {
    double m = 0.0;
    for (const auto &p : v) m = std::max(m, col_norm2(p.second));
    return m;
}

TEST_CASE("Start guess embedding: projected trees agree with the analytic guess and with each other", "[mv_start_embedding], [embedding_trees]") {
    const double prec = 1.0e-3;
    std::unique_ptr<MultiResolutionAnalysis<3>> mra(make_mra());
    std::mt19937 rng(77);
    std::uniform_real_distribution<double> u(-2.0, 2.0);
    for (const SysCase sc : {SysCase{"hlike", 1.0}, SysCase{"lih", 3.0}}) {
        DYNAMIC_SECTION(sc.name) {
            const bn::System sys = bn::make_system(sc.name, sc.Z);
            for (int a = 0; a < sys.N; a++) {
                // the five stored forms of the same guess
                std::array<std::unique_ptr<CTree>, 4> c4;
                for (int j = 0; j < 4; j++) {
                    c4[j] = std::make_unique<CTree>(*mra);
                    std::function<ComplexDouble(const Coord<3> &)> f = [&sys, a, j](const Coord<3> &r) { return bn::start_guess(sys, a, r)[j]; };
                    project<3, ComplexDouble>(prec, *c4[j], f);
                }
                FunctionTree<3, QT> qL(*mra), qS(*mra);
                {
                    AnalyticFunction<3, QT> fL([&sys, a](const Coord<3> &r) { return bn::embed_2q(bn::start_guess(sys, a, r)).L; });
                    AnalyticFunction<3, QT> fS([&sys, a](const Coord<3> &r) { return bn::embed_2q(bn::start_guess(sys, a, r)).S; });
                    project<3, QT>(prec, qL, fL);
                    project<3, QT>(prec, qS, fS);
                }
                FunctionTree<3, BQ> xh(*mra), xb(*mra);
                {
                    AnalyticFunction<3, BQ> fh([&sys, a](const Coord<3> &r) { return bn::embed_biquaternion<HPk>(bn::start_guess(sys, a, r)); });
                    AnalyticFunction<3, BQ> fb([&sys, a](const Coord<3> &r) { return bn::embed_biquaternion<BPk>(bn::start_guess(sys, a, r)); });
                    project<3, BQ>(prec, xh, fh);
                    project<3, BQ>(prec, xb, fb);
                }
                // pointwise: away from the nuclei, the trees reproduce the analytic spinor
                std::vector<std::pair<Coord<3>, bn::Spinor4>> pts;
                while (pts.size() < 200) {
                    const Coord<3> r{u(rng), u(rng), u(rng)};
                    const double d0 = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
                    const double d1 = std::sqrt(r[0] * r[0] + r[1] * r[1] + (r[2] - sys.zH) * (r[2] - sys.zH));
                    if (d0 < 0.3 or (sys.molecule() and d1 < 0.3)) continue;
                    pts.push_back({r, bn::start_guess(sys, a, r)});
                }
                const double tol = 50.0 * prec * std::sqrt(sup_norm_sq(pts));
                for (const auto &p : pts) {
                    bn::Spinor4 s4 = {c4[0]->evalf(p.first), c4[1]->evalf(p.first), c4[2]->evalf(p.first), c4[3]->evalf(p.first)};
                    REQUIRE(col_dist(s4, p.second) < tol);
                    REQUIRE(col_dist(bn::unembed_2q({qL.evalf(p.first), qS.evalf(p.first)}), p.second) < tol);
                    REQUIRE(col_dist(bn::unembed_biquaternion<HPk>(xh.evalf(p.first)), p.second) < tol);
                    REQUIRE(col_dist(bn::unembed_biquaternion<BPk>(xb.evalf(p.first)), p.second) < tol);
                }
                // integrals: <psi|psi> is the same in all five forms
                double n4 = 0.0;
                for (int j = 0; j < 4; j++) n4 += dot(*c4[j], *c4[j]).real();
                const double n2q = dot(qL, qL)[0] + dot(qS, qS)[0], nh = dot(xh, xh)[0], nb = dot(xb, xb)[0];
                REQUIRE(n2q == Catch::Approx(n4).epsilon(10.0 * prec));
                REQUIRE(nh == Catch::Approx(n4).epsilon(10.0 * prec));
                REQUIRE(nb == Catch::Approx(n4).epsilon(10.0 * prec));
            }
        }
    }
}

// An Omega = +1/2 state with smooth shapes (g = exp(-r^2), lower = i k g sigma.r chi_up): the derivatives are accurate, <psi|h0|psi> is not zero.
static bn::Spinor4 smooth_column(const Coord<3> &r) {
    const double k = 0.3, g = std::exp(-(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]));
    return {Cx(g, 0.0), Cx(0.0, 0.0), Cx(0.0, k * g * r[2]), Cx(-k * g * r[1], k * g * r[0])};
}

TEST_CASE("Start guess embedding: the free Dirac operator agrees in the five forms", "[mv_start_embedding], [embedding_h0]") {
    // h0' = M beta + c alpha.p - M (shift -M keeps the numbers small): <psi|h0'|psi> and h0' psi pointwise in 4c, 2q, 1B and 1H
    const double prec = hs_fix::prec, c = c_light, M = c * c;
    std::unique_ptr<MultiResolutionAnalysis<3>> mra(make_mra());
    ABGVOperator<3> D(*mra, 0.0, 0.0);

    // 4c: four complex trees, p = -i d, rows of sigma.p written out as in the 4c drivers
    std::array<std::unique_ptr<CTree>, 4> c4, h4;
    for (int j = 0; j < 4; j++) {
        c4[j] = std::make_unique<CTree>(*mra);
        std::function<ComplexDouble(const Coord<3> &)> f = [j](const Coord<3> &r) { return smooth_column(r)[j]; };
        project<3, ComplexDouble>(prec, *c4[j], f);
        h4[j] = std::make_unique<CTree>(*mra);
    }
    {
        std::array<std::array<std::unique_ptr<CTree>, 4>, 3> d;
        for (int k = 0; k < 3; k++)
            for (int j = 0; j < 4; j++) {
                d[k][j] = std::make_unique<CTree>(*mra);
                apply(*d[k][j], D, *c4[j], k);
            }
        const ComplexDouble mi = ComplexDouble(0.0, -c); // -i c
        for (int j = 0; j < 4; j++) {
            const int off = (j < 2) ? 2 : 0, row = j % 2;
            FunctionTreeVector<3, ComplexDouble> v;
            v.push_back({ComplexDouble((j < 2 ? M : -M) - M, 0.0), c4[j].get()});
            if (row == 0) {
                v.push_back({mi, d[2][off].get()});
                v.push_back({mi, d[0][off + 1].get()});
                v.push_back({mi * ComplexDouble(0.0, -1.0), d[1][off + 1].get()});
            } else {
                v.push_back({mi, d[0][off].get()});
                v.push_back({mi * ComplexDouble(0.0, 1.0), d[1][off].get()});
                v.push_back({-mi, d[2][off + 1].get()});
            }
            add(prec, *h4[j], v);
        }
    }
    double e4 = 0.0;
    for (int j = 0; j < 4; j++) e4 += dot(*c4[j], *h4[j]).real();

    // 1H and 1B: the fused operator of src/mv
    auto run_bq = [&](auto pk_tag, double &e, FunctionTree<3, BQ> &out) {
        using Pk = decltype(pk_tag);
        FunctionTree<3, BQ> x(*mra);
        AnalyticFunction<3, BQ> f([](const Coord<3> &r) { return Pk::pack(smooth_column(r)); });
        project<3, BQ>(prec, x, f);
        mvn::apply_dirac<Pk>(out, D, x, M, -M, c);
        e = dot(x, out)[0];
    };
    FunctionTree<3, BQ> oh(*mra), ob(*mra);
    double eh = 0.0, eb = 0.0;
    run_bq(HPk(), eh, oh);
    run_bq(BPk(), eb, ob);

    // 2q: the fused (L, S) operator of src/mv/QuatPairKernels.h
    FunctionTree<3, QT> qL(*mra), qS(*mra), oL(*mra), oS(*mra);
    {
        AnalyticFunction<3, QT> fL([](const Coord<3> &r) { return bn::embed_2q(smooth_column(r)).L; });
        AnalyticFunction<3, QT> fS([](const Coord<3> &r) { return bn::embed_2q(smooth_column(r)).S; });
        project<3, QT>(prec, qL, fL);
        project<3, QT>(prec, qS, fS);
        mvn::apply_dirac_qq(oL, oS, D, qL, qS, M, -M, c);
    }
    const double eq = dot(qL, oL)[0] + dot(qS, oS)[0];

    // <psi|h0'|psi> agrees (10^-3 relative: it is a derivative expectation value at prec 1e-4)
    REQUIRE(std::abs(e4) > 1.0e-3);
    REQUIRE(eh == Catch::Approx(e4).epsilon(1.0e-3));
    REQUIRE(eb == Catch::Approx(e4).epsilon(1.0e-3));
    REQUIRE(eq == Catch::Approx(e4).epsilon(1.0e-3));

    // h0' psi pointwise, as Dirac columns
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> u(-1.5, 1.5);
    double mx = 0.0;
    std::vector<Coord<3>> pts;
    for (int n = 0; n < 60; n++) {
        pts.push_back({u(rng), u(rng), u(rng)});
        for (int j = 0; j < 4; j++) mx = std::max(mx, std::abs(h4[j]->evalf(pts.back())));
    }
    for (const Coord<3> &r : pts) {
        const bn::Spinor4 s4 = {h4[0]->evalf(r), h4[1]->evalf(r), h4[2]->evalf(r), h4[3]->evalf(r)};
        REQUIRE(col_dist(bn::unembed_biquaternion<HPk>(oh.evalf(r)), s4) < 0.03 * mx);
        REQUIRE(col_dist(bn::unembed_biquaternion<BPk>(ob.evalf(r)), s4) < 0.03 * mx);
        REQUIRE(col_dist(bn::unembed_2q({oL.evalf(r), oS.evalf(r)}), s4) < 0.03 * mx);
    }
}

} // namespace mv_start_embedding
