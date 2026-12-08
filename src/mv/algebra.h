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

#include <array>
#include <cstdint>

namespace mrcpp {
namespace mv {

/** @brief Blade = bitmask over generators (bit i = gamma_i). Generators 0..P-1 square to +1, P..P+Q-1 to -1. */
struct BladeProduct {
    int sign;       // +1, -1 or 0 (never 0 for non-degenerate metrics)
    unsigned mask;  // resulting blade
};

/** @brief Product of two blades given as bitmasks: sign from sorting swaps times metric of repeated generators. */
constexpr BladeProduct blade_product(unsigned a, unsigned b, int P, int /*Q*/) {
    int swaps = 0;
    for (int i = 0; i < 32; i++) {
        if (((b >> i) & 1u) == 0) continue;
        // generators of a with index higher than i must pass over b_i
        unsigned higher = a >> (i + 1);
        for (; higher; higher &= (higher - 1)) swaps++;
    }
    int sign = (swaps % 2 == 0) ? 1 : -1;
    unsigned common = a & b;
    for (int i = 0; i < 32; i++) {
        if (((common >> i) & 1u) != 0 and i >= P) sign = -sign; // negative-metric generator squares to -1
    }
    return {sign, a ^ b};
}

/** @brief Algebra with metric Cl(P,Q) and an ordered list of stored blades (bitmasks). */
template <int P, int Q, unsigned... BladeMasks> struct Algebra {
    static constexpr int p = P;
    static constexpr int q = Q;
    static constexpr int N = sizeof...(BladeMasks);
    static constexpr std::array<unsigned, N> blades{BladeMasks...};
    /// position of a blade in the stored list, -1 if absent
    static constexpr int index_of(unsigned mask) {
        for (int i = 0; i < N; i++) {
            if (blades[i] == mask) return i;
        }
        return -1;
    }
};

// Even subalgebra of Cl(1,3) (Dirac-Hestenes spinor): 1, g01, g02, g03, g12, g13, g23, I   (bit i = gamma_i)
using Even13 = Algebra<1, 3, 0b0000, 0b0011, 0b0101, 0b1001, 0b0110, 0b1010, 0b1100, 0b1111>;
// Even subalgebra of Cl(3,0): quaternions 1, e12, e13, e23
using Even30 = Algebra<3, 0, 0b000, 0b011, 0b101, 0b110>;
// "Complex scalar" span{1, B}, B = g2 g1 = - g12  (sign handled by the tables)
using C_B = Algebra<1, 3, 0b0000, 0b0110>;

/** @brief Signed permutation of channels: out[idx[i]] += sign[i] * in[i]. Applied in the algebra's blade order. */
template <int N> struct SignedPerm {
    std::array<int, N> idx{};
    std::array<int, N> sign{};
    template <class T> void apply(const T *const *in, T **out) const {
        for (int i = 0; i < N; i++) out[idx[i]] = in[i];
    }
};

/** @brief Channel map of left multiplication x -> s * (blade m) x within algebra A (must stay inside A). Aborts at compile time if not closed. */
template <class A> constexpr SignedPerm<A::N> left_mult(unsigned m, int s = 1) {
    SignedPerm<A::N> sp;
    for (int i = 0; i < A::N; i++) {
        auto pr = blade_product(m, A::blades[i], A::p, A::q);
        sp.idx[i] = A::index_of(pr.mask);
        sp.sign[i] = s * pr.sign;
    }
    return sp;
}

/** @brief Channel map of right multiplication x -> s * x (blade m). */
template <class A> constexpr SignedPerm<A::N> right_mult(unsigned m, int s = 1) {
    SignedPerm<A::N> sp;
    for (int i = 0; i < A::N; i++) {
        auto pr = blade_product(A::blades[i], m, A::p, A::q);
        sp.idx[i] = A::index_of(pr.mask);
        sp.sign[i] = s * pr.sign;
    }
    return sp;
}

/** @brief Sandwich x -> s * (blade a) x (blade b), e.g. gamma_0 x gamma_0 (intermediate may leave A, the result must not). */
template <class A> constexpr SignedPerm<A::N> sandwich(unsigned a, unsigned b, int s = 1) {
    SignedPerm<A::N> sp;
    for (int i = 0; i < A::N; i++) {
        auto l = blade_product(a, A::blades[i], A::p, A::q);
        auto r = blade_product(l.mask, b, A::p, A::q);
        sp.idx[i] = A::index_of(r.mask);
        sp.sign[i] = s * l.sign * r.sign;
    }
    return sp;
}

/** @brief Composition: first f then g. */
template <int N> constexpr SignedPerm<N> compose(const SignedPerm<N> &f, const SignedPerm<N> &g) {
    SignedPerm<N> r;
    for (int i = 0; i < N; i++) {
        r.idx[i] = g.idx[f.idx[i]];
        r.sign[i] = f.sign[i] * g.sign[f.idx[i]];
    }
    return r;
}

} // namespace mv
} // namespace mrcpp
