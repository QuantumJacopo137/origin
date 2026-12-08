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

#include "mv/hestenes.h"

#include <complex>
#include <random>

using namespace mrcpp::mv;
using namespace mrcpp::mv::hestenes;

namespace mv_hestenes_algebra {

using Col = std::array<Cx, 4>;

// ---- explicit 4c reference (Dirac-Pauli representation), independent of the blade tables ----
static Col times_i(const Col &v) { return {v[0] * Cx(0, 1), v[1] * Cx(0, 1), v[2] * Cx(0, 1), v[3] * Cx(0, 1)}; }
static Col beta4(const Col &v) { return {v[0], v[1], -v[2], -v[3]}; }
static std::array<Cx, 2> pauli(int k, Cx u, Cx v) {
    switch (k) {
        case 0: return {v, u};
        case 1: return {Cx(0, -1) * v, Cx(0, 1) * u};
        default: return {u, -v};
    }
}
static Col alpha4(int k, const Col &v) {
    const auto lo = pauli(k, v[2], v[3]), up = pauli(k, v[0], v[1]); // alpha_k = [[0, s_k], [s_k, 0]]
    return {lo[0], lo[1], up[0], up[1]};
}
static Col T4(const Col &v) { // diag(i s2, i s2) K
    const Cx a = std::conj(v[0]), b = std::conj(v[1]), d = std::conj(v[2]), f = std::conj(v[3]);
    return {b, -a, f, -d};
}
static Cx h4(const Col &v, const Col &w) {
    Cx s = 0.0;
    for (int i = 0; i < 4; i++) s += std::conj(v[i]) * w[i];
    return s;
}

static std::vector<Col> sample_columns() {
    std::vector<Col> out;
    for (int k = 0; k < 4; k++)
        for (Cx z : {Cx(1, 0), Cx(0, 1)}) {
            Col v{};
            v[k] = z;
            out.push_back(v);
        }
    std::mt19937 rng(7351);
    std::uniform_int_distribution<int> d(-3, 3);
    for (int n = 0; n < 32; n++) out.push_back({Cx(d(rng), d(rng)), Cx(d(rng), d(rng)), Cx(d(rng), d(rng)), Cx(d(rng), d(rng))});
    return out;
}
static BQ random_spinor(std::mt19937 &rng) {
    std::normal_distribution<double> d(0.0, 1.0);
    BQ X;
    for (int i = 0; i < 8; i++) X[i] = d(rng);
    return X;
}
static double dist(const BQ &a, const BQ &b) {
    double s = 0.0;
    for (int i = 0; i < 8; i++) s = std::max(s, std::abs(a[i] - b[i]));
    return s;
}
static double dist(const Ham &a, const Ham &b) {
    double s = 0.0;
    for (int i = 0; i < 4; i++) s = std::max(s, std::abs(a[i] - b[i]));
    return s;
}

TEST_CASE("Hestenes spinor generators agree with explicit 4x4 matrices", "[mv_hestenes_algebra], [hestenes_generators]") {
    const auto cols = sample_columns();
    for (const Col &v : cols) {
        const BQ X = pack(v);
        const Col u = unpack(X);
        for (int i = 0; i < 4; i++) REQUIRE(std::abs(u[i] - v[i]) == 0.0);
        REQUIRE(dist(apply_perm(i_perm, X), pack(times_i(v))) == 0.0);
        REQUIRE(dist(apply_perm(beta_perm, X), pack(beta4(v))) == 0.0);
        REQUIRE(dist(apply_perm(T_perm, X), pack(T4(v))) == 0.0);
        for (int k = 0; k < 3; k++) REQUIRE(dist(apply_perm(alpha_perm[k], X), pack(alpha4(k, v))) == 0.0);
        // T^2 = -1, T antilinear, T commutes with beta, anticommutes with alpha_k
        const BQ TX = apply_perm(T_perm, X);
        REQUIRE(dist(apply_perm(T_perm, TX), X * -1.0) == 0.0);
        REQUIRE(dist(apply_perm(T_perm, apply_perm(i_perm, X)), apply_perm(i_perm, TX) * -1.0) == 0.0);
        REQUIRE(dist(apply_perm(T_perm, apply_perm(beta_perm, X)), apply_perm(beta_perm, TX)) == 0.0);
        for (int k = 0; k < 3; k++) REQUIRE(dist(apply_perm(T_perm, apply_perm(alpha_perm[k], X)), apply_perm(alpha_perm[k], TX) * -1.0) == 0.0);
    }
}

TEST_CASE("Hestenes overlap h equals the 4c inner product", "[mv_hestenes_algebra], [hestenes_overlap]") {
    const auto cols = sample_columns();
    int wrong_if_conjugated = 0;
    for (const Col &v : cols)
        for (const Col &w : cols) {
            const BQ X = pack(v), Y = pack(w);
            const Cx ref = h4(v, w), got = h(X, Y);
            REQUIRE(std::abs(ref - got) == 0.0);
            // negative control: g(X, YJ) as the imaginary part conjugates the overlap
            const Cx bad(g(X, Y), g(X, apply_perm(i_perm, Y)));
            if (std::abs(bad - ref) > 0.5) wrong_if_conjugated++;
        }
    REQUIRE(wrong_if_conjugated > 100);
}

TEST_CASE("Hestenes Kramers identities, pair density and module product", "[mv_hestenes_algebra], [hestenes_pair]") {
    std::mt19937 rng(11);
    for (int n = 0; n < 50; n++) {
        const BQ U = random_spinor(rng), Y = random_spinor(rng), V = random_spinor(rng);
        const BQ TU = apply_perm(T_perm, U), TY = apply_perm(T_perm, Y);
        const Cx z = h(U, Y), w = h(TU, Y);
        // antiunitarity
        REQUIRE(std::abs(h(TU, TY) - std::conj(z)) < 1e-12);
        REQUIRE(std::abs(h(TU, Y) + h(TY, U)) < 1e-12);
        REQUIRE(std::abs(h(TU, U)) < 1e-12);
        // expanded Gram block [[z, -w*], [w, z*]]
        REQUIRE(std::abs(h(U, TY) + std::conj(w)) < 1e-12);
        // pair density = [z]_J - e2 [w]_J, and k(Y, U) = conj k(U, Y)
        REQUIRE(dist(pair_density_ham(U, Y), qadd(embed_J(z), qscale(qmul(q_e2, embed_J(w)), -1.0))) < 1e-12);
        REQUIRE(dist(from_storage(qconj(pair_density(U, Y))), from_storage(pair_density(Y, U))) < 1e-12);
        // module product reproduces U [z]_J + (T U) [w]_J, and the conjugated density gives the target-side combination
        const QT k = pair_density(U, Y);
        REQUIRE(dist(module_product(U, k), complex_combination(U, z, TU, w)) < 1e-12);
        const Cx z2 = h(U, V), w2 = h(TU, V);
        REQUIRE(dist(module_product(U, pair_density(U, V)), complex_combination(U, z2, TU, w2)) < 1e-12);
        const QT kb = qconj(pair_density(V, U)); // = pair_density(U, V)
        REQUIRE(dist(module_product(U, kb), complex_combination(U, z2, TU, w2)) < 1e-12);
        REQUIRE(dist(module_product(U, pair_density(V, U), true), complex_combination(U, z2, TU, w2)) < 1e-12);
        // T on expanded coefficients (c, d) -> (-d*, c*)
        const Cx c(0.3, -1.1), d(-0.7, 0.4);
        const BQ comb = complex_combination(U, c, TU, d);
        REQUIRE(dist(apply_perm(T_perm, comb), complex_combination(U, -std::conj(d), TU, std::conj(c))) < 1e-12);
    }
}

TEST_CASE("Hestenes quaternion storage is a ring homomorphism", "[mv_hestenes_algebra], [hestenes_storage]") {
    std::mt19937 rng(5);
    std::normal_distribution<double> d(0.0, 1.0);
    for (int n = 0; n < 40; n++) {
        Ham a, b;
        for (int i = 0; i < 4; i++) { a[i] = d(rng); b[i] = d(rng); }
        const QT sa = to_storage(a), sb = to_storage(b);
        REQUIRE(dist(from_storage(sa * sb), qmul(a, b)) < 1e-12);
        REQUIRE(dist(from_storage(to_storage(a)), a) == 0.0);
    }
    // the unit e3 (Hamilton) is g12 = -e12 (Even30)
    REQUIRE(to_storage(q_e3)[1] == -1.0);
}

TEST_CASE("Hestenes paired exchange: module formula equals the explicit 4c sum", "[mv_hestenes_algebra], [hestenes_exchange]") {
    std::mt19937 rng(23);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int npt = 3;
    double C[npt][npt];
    for (int r = 0; r < npt; r++)
        for (int s = 0; s <= r; s++) C[r][s] = C[s][r] = nd(rng);
    for (int pairs = 1; pairs <= 2; pairs++) {
        std::vector<std::array<BQ, npt>> U(pairs);
        std::array<BQ, npt> Y;
        for (auto &u : U)
            for (auto &x : u) x = random_spinor(rng);
        for (auto &x : Y) x = random_spinor(rng);
        for (int r = 0; r < npt; r++) {
            // explicit unrestricted sum over U and T U: K Y(r) = sum_o o(r) sum_s C(r,s) h(o(s), Y(s))
            BQ ref;
            // module form: sum_a U_a(r) (x) sum_s C(r,s) k(U_a(s), Y(s))
            BQ mod;
            for (int a = 0; a < pairs; a++) {
                Cx zs = 0.0, ws = 0.0;
                QT ck;
                for (int s = 0; s < npt; s++) {
                    const BQ TUs = apply_perm(T_perm, U[a][s]);
                    zs += C[r][s] * h(U[a][s], Y[s]);
                    ws += C[r][s] * h(TUs, Y[s]);
                    ck += C[r][s] * pair_density(U[a][s], Y[s]);
                }
                ref += complex_combination(U[a][r], zs, apply_perm(T_perm, U[a][r]), ws);
                mod += module_product(U[a][r], ck);
            }
            REQUIRE(dist(ref, mod) < 1e-11);
        }
    }
    // negative control: twice the first exchange term is not the paired exchange when the partner term is non-zero
    const BQ U = random_spinor(rng), Y = random_spinor(rng), TU = apply_perm(T_perm, U);
    const BQ twice = complex_combination(U, h(U, Y) * 2.0, TU, 0.0);
    REQUIRE(dist(twice, complex_combination(U, h(U, Y), TU, h(TU, Y))) > 1e-3);
}

} // namespace mv_hestenes_algebra
