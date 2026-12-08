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

namespace mrcpp {
namespace mv {

/** @brief One directional pass on interleaved (array-of-structs) multivector data: g = f^T * op, applied to all N channels at once.
 *
 * @details f holds an (K x R) matrix of multivectors, column-major, each element N contiguous doubles: f[(a + K*r)*N + ch].
 * g holds the (R x K) result: g[(r + R*b)*N + ch] = sum_a op(a, b) * f[(a + K*r)*N + ch].
 * op is the real K x K operator, column-major (nullptr = identity, i.e. a plain transpose).
 * The inner loop runs over the N channels with a broadcast operator element: unit-stride, vectorizes, no gather/scatter and no
 * de-interleave copies (Eigen's packed GEMM on 7 x 7 operators spent more time packing than multiplying).
 * If acc is true the result is added to g, otherwise g is overwritten. f and g must not overlap.
 */
template <int N> inline void directional_pass(const double *f, int K, int R, const double *op, double *g, bool acc) {
    if (op == nullptr) {
        for (int r = 0; r < R; r++) {
            for (int b = 0; b < K; b++) {
                const double *src = f + (static_cast<long>(b) + static_cast<long>(K) * r) * N;
                double *dst = g + (static_cast<long>(r) + static_cast<long>(R) * b) * N;
                if (acc) {
                    for (int ch = 0; ch < N; ch++) dst[ch] += src[ch];
                } else {
                    for (int ch = 0; ch < N; ch++) dst[ch] = src[ch];
                }
            }
        }
        return;
    }
    for (int r = 0; r < R; r++) {
        const double *blk = f + static_cast<long>(K) * r * N;
        for (int b = 0; b < K; b++) {
            const double *ob = op + static_cast<long>(K) * b; // column b of op
            double s[N];
            for (int ch = 0; ch < N; ch++) s[ch] = 0.0;
            for (int a = 0; a < K; a++) {
                const double w = ob[a];
                const double *x = blk + static_cast<long>(a) * N;
                for (int ch = 0; ch < N; ch++) s[ch] += w * x[ch];
            }
            double *dst = g + (static_cast<long>(r) + static_cast<long>(R) * b) * N;
            if (acc) {
                for (int ch = 0; ch < N; ch++) dst[ch] += s[ch];
            } else {
                for (int ch = 0; ch < N; ch++) dst[ch] = s[ch];
            }
        }
    }
}

} // namespace mv
} // namespace mrcpp
