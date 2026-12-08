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

#pragma once

// Explicit 4c reference (Dirac-Pauli representation) shared by the packing tests: independent of every blade table.
// The 2x2 complex matrices of the biquaternion packing (M(B) = [[a, d], [b, f]], e_k -> -i sigma_k, I -> i) are in Mat2.
#include "mv/Multivector.h"
#include "mv/algebra.h"

#include <algorithm>
#include <array>
#include <complex>
#include <random>
#include <vector>

namespace ref4c {

using Cx = std::complex<double>;
using Col = std::array<Cx, 4>;
using BQ = mrcpp::mv::Biquaternion;
using Mat2 = std::array<Cx, 4>; // row-major [[m0, m1], [m2, m3]]

inline Col times_i(const Col &v) { return {v[0] * Cx(0, 1), v[1] * Cx(0, 1), v[2] * Cx(0, 1), v[3] * Cx(0, 1)}; }
inline Col beta4(const Col &v) { return {v[0], v[1], -v[2], -v[3]}; }
inline std::array<Cx, 2> pauli(int k, Cx u, Cx v) {
    switch (k) {
        case 0: return {v, u};
        case 1: return {Cx(0, -1) * v, Cx(0, 1) * u};
        default: return {u, -v};
    }
}
inline Col alpha4(int k, const Col &v) {
    const auto lo = pauli(k, v[2], v[3]), up = pauli(k, v[0], v[1]); // alpha_k = [[0, s_k], [s_k, 0]]
    return {lo[0], lo[1], up[0], up[1]};
}
inline Col T4(const Col &v) { // diag(i s2, i s2) K
    const Cx a = std::conj(v[0]), b = std::conj(v[1]), d = std::conj(v[2]), f = std::conj(v[3]);
    return {b, -a, f, -d};
}
inline Cx h4(const Col &v, const Col &w) {
    Cx s = 0.0;
    for (int i = 0; i < 4; i++) s += std::conj(v[i]) * w[i];
    return s;
}
inline Col scaled(const Col &v, double s) { return {v[0] * s, v[1] * s, v[2] * s, v[3] * s}; }
inline Col cscaled(const Col &v, Cx s) { return {v[0] * s, v[1] * s, v[2] * s, v[3] * s}; }
inline Col plus(const Col &a, const Col &b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]}; }

inline std::vector<Col> sample_columns(unsigned seed = 7351, int nrand = 32) {
    std::vector<Col> out;
    for (int k = 0; k < 4; k++)
        for (Cx z : {Cx(1, 0), Cx(0, 1)}) {
            Col v{};
            v[k] = z;
            out.push_back(v);
        }
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> d(-3, 3);
    for (int n = 0; n < nrand; n++) out.push_back({Cx(d(rng), d(rng)), Cx(d(rng), d(rng)), Cx(d(rng), d(rng)), Cx(d(rng), d(rng))});
    return out;
}
inline Col random_column(std::mt19937 &rng) {
    std::normal_distribution<double> d(0.0, 1.0);
    return {Cx(d(rng), d(rng)), Cx(d(rng), d(rng)), Cx(d(rng), d(rng)), Cx(d(rng), d(rng))};
}
inline double dist(const Col &a, const Col &b) {
    double s = 0.0;
    for (int i = 0; i < 4; i++) s = std::max(s, std::abs(a[i] - b[i]));
    return s;
}
inline double dist(const BQ &a, const BQ &b) {
    double s = 0.0;
    for (int i = 0; i < 8; i++) s = std::max(s, std::abs(a[i] - b[i]));
    return s;
}

// ---- 2x2 complex matrices of the biquaternion algebra (independent of the blade tables, only the channel meaning is used) ----
inline Mat2 mmul(const Mat2 &A, const Mat2 &B) { return {A[0] * B[0] + A[1] * B[2], A[0] * B[1] + A[1] * B[3], A[2] * B[0] + A[3] * B[2], A[2] * B[1] + A[3] * B[3]}; }
inline Mat2 mconj(const Mat2 &A) { return {std::conj(A[0]), std::conj(A[1]), std::conj(A[2]), std::conj(A[3])}; }
inline double mdist(const Mat2 &A, const Mat2 &B) {
    double s = 0.0;
    for (int i = 0; i < 4; i++) s = std::max(s, std::abs(A[i] - B[i]));
    return s;
}
inline const Mat2 sig1 = {Cx(0, 0), Cx(1, 0), Cx(1, 0), Cx(0, 0)};
inline const Mat2 sig3 = {Cx(1, 0), Cx(0, 0), Cx(0, 0), Cx(-1, 0)};
inline const Mat2 isig2 = {Cx(0, 0), Cx(1, 0), Cx(-1, 0), Cx(0, 0)}; // i sigma_2 = [[0, 1], [-1, 0]]
inline Mat2 sigma(int k) {
    if (k == 0) return sig1;
    if (k == 1) return {Cx(0, 0), Cx(0, -1), Cx(0, 1), Cx(0, 0)};
    return sig3;
}
/// Raw matrix of a stored 8-channel element with z_mu = P_mu + i Q_mu (no 1/sqrt(2)): M = z0 + sum z_k (-i sigma_k).
/// Channels (Even13 order 1, g01, g02, g03, g12, g13, g23, I): P = (X0, X6, -X5, X4), Q = (X7, -X1, -X2, -X3).
inline Mat2 raw_matrix(const BQ &X) {
    const double P[4] = {X[0], X[6], -X[5], X[4]}, Q[4] = {X[7], -X[1], -X[2], -X[3]};
    Cx z[4];
    for (int k = 0; k < 4; k++) z[k] = Cx(P[k], Q[k]);
    Mat2 M = {z[0], Cx(0, 0), Cx(0, 0), z[0]};
    for (int k = 0; k < 3; k++) {
        const Mat2 s = sigma(k);
        for (int e = 0; e < 4; e++) M[e] += z[k + 1] * Cx(0, -1) * s[e];
    }
    return M;
}

} // namespace ref4c
