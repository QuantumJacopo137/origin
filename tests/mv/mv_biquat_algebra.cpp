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

#include "mv/biquat.h"
#include "packing_ref4c.h"

#include <complex>
#include <random>

using namespace mrcpp::mv;
namespace bq = mrcpp::mv::biquat;
namespace hs = mrcpp::mv::hestenes;
using namespace ref4c;
using QT = mrcpp::mv::Quaternion;

namespace mv_biquat_algebra {

static BQ random_spinor(std::mt19937 &rng) {
    std::normal_distribution<double> d(0.0, 1.0);
    BQ X;
    for (int i = 0; i < 8; i++) X[i] = d(rng);
    return X;
}
static BQ blade(int channel, double s = 1.0) {
    BQ b;
    b[channel] = s;
    return b;
}
// central pseudoscalar I = g0123 (channel 7); s_k = I e_k = -g0k (channels 1, 2, 3 with sign -1)
static BQ I_blade() { return blade(7); }
static BQ s_blade(int k) { return blade(k + 1, -1.0); }
static BQ apply(const SignedPerm<8> &P, const BQ &X) { return hs::apply_perm(P, X); }
static const double tol = 1e-13;

TEST_CASE("Biquaternion channels carry the complex 2x2 algebra (ring homomorphism)", "[mv_biquat_algebra], [biquat_matrix]") {
    std::mt19937 rng(3);
    for (int n = 0; n < 50; n++) {
        const BQ X = random_spinor(rng), Y = random_spinor(rng);
        // M(XY) = M(X) M(Y): the Even13 geometric product is the complex 2x2 matrix product
        REQUIRE(mdist(raw_matrix(X * Y), mmul(raw_matrix(X), raw_matrix(Y))) < tol);
        REQUIRE(mdist(raw_matrix(X + Y), raw_matrix(X)) > 1e-3); // the map is not constant
    }
    // I -> i 1, s_k -> sigma_k, e_k -> -i sigma_k
    REQUIRE(mdist(raw_matrix(I_blade()), {Cx(0, 1), Cx(0, 0), Cx(0, 0), Cx(0, 1)}) == 0.0);
    for (int k = 0; k < 3; k++) REQUIRE(mdist(raw_matrix(s_blade(k)), sigma(k)) == 0.0);
}

TEST_CASE("Biquaternion packing is the (a+f, i(b+d), b-d, i(a-f)) map with sqrt(2) storage", "[mv_biquat_algebra], [biquat_pack]") {
    for (const Col &v : sample_columns()) {
        const BQ X = bq::pack(v);
        REQUIRE(dist(bq::unpack(X), v) < tol);
        // raw matrix of the stored element is sqrt(2) [[a, d], [b, f]]
        const Mat2 M = raw_matrix(X);
        const Mat2 ref = {v[0] * std::sqrt(2.0), v[2] * std::sqrt(2.0), v[1] * std::sqrt(2.0), v[3] * std::sqrt(2.0)};
        REQUIRE(mdist(M, ref) < tol);
        // orthonormal coefficients: the sum of the eight squared channels is psi^dagger psi
        double s = 0.0;
        for (int i = 0; i < 8; i++) s += X[i] * X[i];
        REQUIRE(std::abs(s - h4(v, v).real()) < tol);
    }
    // the column (1, 0, 0, 0) is B = (1 + I e3)/2 unscaled: z0 = 1/2, z3 = i/2 (times sqrt(2) in storage)
    const BQ X1 = bq::pack({Cx(1, 0), Cx(0, 0), Cx(0, 0), Cx(0, 0)});
    REQUIRE(std::abs(X1[0] - std::sqrt(0.5)) < 1e-15);
    REQUIRE(std::abs(hs::split(X1).P[3]) < 1e-15);
    REQUIRE(std::abs(hs::split(X1).Q[3] - std::sqrt(0.5)) < 1e-15); // z3 = i/sqrt(2)
    // negative control: without the sqrt(2) the norm is psi^dagger psi / 2
    BQ half = X1;
    half *= bq::inv_sqrt2;
    REQUIRE(std::abs(hs::g(half, half) - 0.5) < 1e-14);
    REQUIRE(std::abs(hs::g(X1, X1) - 1.0) < 1e-14);
}

TEST_CASE("Biquaternion generators agree with explicit 4x4 matrices", "[mv_biquat_algebra], [biquat_generators]") {
    for (const Col &v : sample_columns()) {
        const BQ X = bq::pack(v);
        REQUIRE(dist(apply(bq::i_perm, X), bq::pack(times_i(v))) < tol);
        REQUIRE(dist(apply(bq::beta_perm, X), bq::pack(beta4(v))) < tol);
        REQUIRE(dist(apply(bq::T_perm, X), bq::pack(T4(v))) < tol);
        for (int k = 0; k < 3; k++) REQUIRE(dist(apply(bq::alpha_perm[k], X), bq::pack(alpha4(k, v))) < tol);
        // T^2 = -1, T antilinear, T commutes with beta, anticommutes with alpha_k
        const BQ TX = apply(bq::T_perm, X);
        REQUIRE(dist(apply(bq::T_perm, TX), X * -1.0) == 0.0);
        REQUIRE(dist(apply(bq::T_perm, apply(bq::i_perm, X)), apply(bq::i_perm, TX) * -1.0) == 0.0);
        REQUIRE(dist(apply(bq::T_perm, apply(bq::beta_perm, X)), apply(bq::beta_perm, TX)) == 0.0);
        for (int k = 0; k < 3; k++) REQUIRE(dist(apply(bq::T_perm, apply(bq::alpha_perm[k], X)), apply(bq::alpha_perm[k], TX) * -1.0) == 0.0);
        // T then i
        REQUIRE(dist(apply(bq::TJ_perm, X), apply(bq::i_perm, TX)) == 0.0);
    }
}

TEST_CASE("Biquaternion tables equal the products with the basis elements", "[mv_biquat_algebra], [biquat_tables]") {
    std::mt19937 rng(8);
    for (int n = 0; n < 30; n++) {
        const BQ X = random_spinor(rng);
        // i = I B = B I (central)
        REQUIRE(dist(apply(bq::i_perm, X), I_blade() * X) == 0.0);
        REQUIRE(dist(apply(bq::i_perm, X), X * I_blade()) == 0.0);
        // beta[B] = B s3, alpha_k[B] = s_k B s1, B* = g0 B g0 (coefficients conjugated)
        REQUIRE(dist(apply(bq::beta_perm, X), X * s_blade(2)) == 0.0);
        for (int k = 0; k < 3; k++) REQUIRE(dist(apply(bq::alpha_perm[k], X), s_blade(k) * X * s_blade(0)) == 0.0);
        // matrix level: sigma_k M sigma_1, M sigma_3, i sigma_2 M^* (independent of the tables)
        for (int k = 0; k < 3; k++) REQUIRE(mdist(raw_matrix(apply(bq::alpha_perm[k], X)), mmul(mmul(sigma(k), raw_matrix(X)), sig1)) < tol);
        REQUIRE(mdist(raw_matrix(apply(bq::beta_perm, X)), mmul(raw_matrix(X), sig3)) < tol);
        REQUIRE(mdist(raw_matrix(apply(bq::T_perm, X)), mmul(isig2, mconj(raw_matrix(X)))) < tol);
        REQUIRE(mdist(raw_matrix(apply(bq::conj_perm, X)), mconj(raw_matrix(X))) > 1e-3); // B* (coefficients) is not the entrywise conjugate of M
        // B* conjugates the complex coefficients: P unchanged, Q -> -Q
        const hs::PQ a = hs::split(X), b = hs::split(apply(bq::conj_perm, X));
        for (int k = 0; k < 4; k++) {
            REQUIRE(a.P[k] == b.P[k]);
            REQUIRE(a.Q[k] == -b.Q[k]);
        }
    }
    // T sign: as a table T is the Hestenes T (g0 X g013 = -X* e2), not the doc's B* e2 (= minus that); the explicit 4x4 matrices decide
    for (int ch = 0; ch < 8; ch++) {
        REQUIRE(bq::T_perm.idx[ch] == hs::T_perm.idx[ch]);
        REQUIRE(bq::T_perm.sign[ch] == hs::T_perm.sign[ch]);
    }
    {
        std::mt19937 rng3(10);
        const Col v = random_column(rng3);
        const BQ X = bq::pack(v);
        const BQ doc_T = apply(bq::conj_perm, X) * blade(5, -1.0); // e2 = -g13 (channel 5)
        REQUIRE(dist(doc_T, bq::pack(T4(v))) > 1e-3);            // the doc's T = B^* e2 is minus the 4c T
        REQUIRE(dist(doc_T * -1.0, bq::pack(T4(v))) < tol);
    }
    // the biquaternion tables are different tables from the Hestenes ones (negative control: Hestenes i on biquaternion data is wrong)
    std::mt19937 rng2(9);
    const Col v = random_column(rng2);
    const BQ X = bq::pack(v);
    REQUIRE(dist(apply(hs::i_perm, X), bq::pack(times_i(v))) > 1e-3);
    REQUIRE(dist(apply(hs::alpha_perm[0], X), bq::pack(alpha4(0, v))) > 1e-3);
    REQUIRE(dist(apply(hs::beta_perm, X), bq::pack(beta4(v))) > 1e-3);
}

TEST_CASE("Biquaternion overlap h equals the 4c inner product", "[mv_biquat_algebra], [biquat_overlap]") {
    const auto cols = sample_columns();
    int wrong_if_conjugated = 0, wrong_if_hestenes_i = 0;
    for (const Col &v : cols)
        for (const Col &w : cols) {
            const BQ X = bq::pack(v), Y = bq::pack(w);
            const Cx ref = h4(v, w), got = bq::h(X, Y);
            REQUIRE(std::abs(ref - got) < tol);
            // negative controls: g(X, I Y) as the imaginary part conjugates the overlap; hestenes::i_perm on biquaternion data is not i
            const Cx bad(bq::g(X, Y), bq::g(X, apply(bq::i_perm, Y)));
            if (std::abs(bad - ref) > 0.5) wrong_if_conjugated++;
            const Cx bad2(bq::g(X, Y), bq::g(apply(hs::i_perm, X), Y));
            if (std::abs(bad2 - ref) > 0.5) wrong_if_hestenes_i++;
        }
    REQUIRE(wrong_if_conjugated > 100);
    REQUIRE(wrong_if_hestenes_i > 100);
    // h(X, I X) = i g(X, X); trace of the Frobenius product: h = tr(M(X)^dagger M(Y)) / 2 for the raw matrices
    std::mt19937 rng(4);
    const BQ X = random_spinor(rng), Y = random_spinor(rng);
    const Mat2 A = raw_matrix(X), B = raw_matrix(Y);
    Cx tr = 0.0;
    for (int e = 0; e < 4; e++) tr += std::conj(A[e]) * B[e];
    REQUIRE(std::abs(bq::h(X, Y) - 0.5 * tr) < tol);
}

TEST_CASE("Biquaternion Kramers identities, pair density and module product", "[mv_biquat_algebra], [biquat_pair]") {
    std::mt19937 rng(11);
    for (int n = 0; n < 50; n++) {
        const BQ U = random_spinor(rng), Y = random_spinor(rng), V = random_spinor(rng);
        const BQ TU = apply(bq::T_perm, U), TY = apply(bq::T_perm, Y);
        const Cx z = bq::h(U, Y), w = bq::h(TU, Y);
        REQUIRE(std::abs(bq::h(TU, TY) - std::conj(z)) < 1e-12);
        REQUIRE(std::abs(bq::h(TU, Y) + bq::h(TY, U)) < 1e-12);
        REQUIRE(std::abs(bq::h(TU, U)) < 1e-12);
        REQUIRE(std::abs(bq::h(U, TY) + std::conj(w)) < 1e-12);
        // pair density = [z]_J - e2 [w]_J (Hamilton form), k(Y, U) = conj k(U, Y)
        const hs::Ham k = bq::pair_density_ham(U, Y);
        const hs::Ham ref = hs::qadd(hs::embed_J(z), hs::qscale(hs::qmul(hs::q_e2, hs::embed_J(w)), -1.0));
        for (int i = 0; i < 4; i++) REQUIRE(std::abs(k[i] - ref[i]) < 1e-12);
        const QT kc = bq::qconj(bq::pair_density(U, Y)), kyu = bq::pair_density(Y, U);
        for (int i = 0; i < 4; i++) REQUIRE(std::abs(kc[i] - kyu[i]) < 1e-12);
        // module product reproduces U z + (T U) w, also with the conjugated density
        const QT kk = bq::pair_density(U, Y);
        REQUIRE(dist(bq::module_product(U, kk), bq::complex_combination(U, z, TU, w)) < 1e-12);
        const Cx z2 = bq::h(U, V), w2 = bq::h(TU, V);
        REQUIRE(dist(bq::module_product(U, bq::pair_density(V, U), true), bq::complex_combination(U, z2, TU, w2)) < 1e-12);
        REQUIRE(dist(bq::module_product(U, bq::qconj(bq::pair_density(V, U))), bq::complex_combination(U, z2, TU, w2)) < 1e-12);
        // T on expanded coefficients (c, d) -> (-d*, c*)
        const Cx c(0.3, -1.1), d(-0.7, 0.4);
        REQUIRE(dist(apply(bq::T_perm, bq::complex_combination(U, c, TU, d)), bq::complex_combination(U, -std::conj(d), TU, std::conj(c))) < 1e-12);
    }
}

TEST_CASE("Biquaternion pair density and module product equal the explicit 4c formulas", "[mv_biquat_algebra], [biquat_pair_4c]") {
    std::mt19937 rng(12);
    for (int n = 0; n < 30; n++) {
        const Col u = random_column(rng), y = random_column(rng);
        const BQ U = bq::pack(u), Y = bq::pack(y);
        const Cx z = h4(u, y), w = h4(T4(u), y);
        const Col ref4 = plus(cscaled(u, z), cscaled(T4(u), w)); // u z + (T u) w
        REQUIRE(dist(bq::unpack(bq::module_product(U, bq::pair_density(U, Y))), ref4) < 1e-12);
        // the same with the Hestenes packing of the same columns: different channels, same physical column
        REQUIRE(dist(hs::unpack(hs::module_product(hs::pack(u), hs::pair_density(hs::pack(u), hs::pack(y)))), ref4) < 1e-12);
    }
}

TEST_CASE("Biquaternion paired exchange: module formula equals the explicit 4c sum", "[mv_biquat_algebra], [biquat_exchange]") {
    std::mt19937 rng(23);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int npt = 3;
    double C[npt][npt];
    for (int r = 0; r < npt; r++)
        for (int s = 0; s <= r; s++) C[r][s] = C[s][r] = nd(rng);
    for (int pairs = 1; pairs <= 2; pairs++) {
        std::vector<std::array<Col, npt>> U(pairs);
        std::array<Col, npt> Y;
        for (auto &u : U)
            for (auto &x : u) x = random_column(rng);
        for (auto &x : Y) x = random_column(rng);
        for (int r = 0; r < npt; r++) {
            Col ref{};            // explicit 4c sum over U and T U: K Y(r) = sum_o o(r) sum_s C(r,s) <o(s)|Y(s)>
            BQ mod;               // module form in the biquaternion packing
            for (int a = 0; a < pairs; a++) {
                QT ck;
                for (int s = 0; s < npt; s++) ck += C[r][s] * bq::pair_density(bq::pack(U[a][s]), bq::pack(Y[s]));
                mod += bq::module_product(bq::pack(U[a][r]), ck);
                Cx zs = 0.0, ws = 0.0;
                for (int s = 0; s < npt; s++) {
                    zs += C[r][s] * h4(U[a][s], Y[s]);
                    ws += C[r][s] * h4(T4(U[a][s]), Y[s]);
                }
                ref = plus(ref, plus(cscaled(U[a][r], zs), cscaled(T4(U[a][r]), ws)));
            }
            REQUIRE(dist(bq::unpack(mod), ref) < 1e-11);
        }
    }
    // negative controls
    const Col u = random_column(rng), y = random_column(rng);
    const BQ U = bq::pack(u), Y = bq::pack(y), TU = apply(bq::T_perm, U);
    // (1) twice the first exchange term is not the paired exchange when the partner term is non-zero
    const BQ twice = bq::complex_combination(U, bq::h(U, Y) * 2.0, TU, 0.0);
    REQUIRE(dist(twice, bq::complex_combination(U, bq::h(U, Y), TU, bq::h(TU, Y))) > 1e-3);
    // (2) multiplying by the full biquaternion U^dagger Y instead of its complex trace t gives a different operator
    const BQ full = U * (mrcpp::mv::conj(U) * Y);
    REQUIRE(dist(full, bq::complex_combination(U, bq::h(U, Y), TU, 0.0)) > 1e-3);
}

} // namespace mv_biquat_algebra
