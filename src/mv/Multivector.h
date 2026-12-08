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

#include "mv/algebra.h"

#include <Eigen/Core>

#include <array>
#include <cmath>
#include <ostream>

namespace mrcpp {
namespace mv {

/// Empty tag base class so that generic code can recognise multivector number types
struct MultivectorTag {};

/** @brief Number type whose value is a multivector of the algebra Alg: N real coefficients (one per stored blade).
 *
 * @details Used as the coefficient type T of FunctionTree<3, T>, so that a tree node stores a field of
 * multivectors. Arithmetic: sum and real scaling are channel-wise, operator* is the geometric product
 * (the stored blade set must be closed under products, e.g. Even13). A real number converts to the
 * scalar blade, so 1.0 is the identity of the product and 0.0 the zero multivector.
 */
template <class Alg> struct Multivector : MultivectorTag {
    static constexpr int N = Alg::N;
    std::array<double, N> c{};

    constexpr Multivector() = default;
    constexpr Multivector(double s) { c[0] = s; } // real number -> scalar blade (blade 0 must be the scalar)

    constexpr double &operator[](int i) { return c[i]; }
    constexpr const double &operator[](int i) const { return c[i]; }

    constexpr Multivector &operator+=(const Multivector &o) { for (int i = 0; i < N; i++) c[i] += o.c[i]; return *this; }
    constexpr Multivector &operator-=(const Multivector &o) { for (int i = 0; i < N; i++) c[i] -= o.c[i]; return *this; }
    constexpr Multivector &operator*=(double s) { for (int i = 0; i < N; i++) c[i] *= s; return *this; }
    constexpr Multivector &operator/=(double s) { for (int i = 0; i < N; i++) c[i] /= s; return *this; }
    constexpr Multivector operator-() const { Multivector r; for (int i = 0; i < N; i++) r.c[i] = -c[i]; return r; }
    constexpr bool operator==(const Multivector &o) const { return c == o.c; }
    constexpr bool operator!=(const Multivector &o) const { return c != o.c; }

    /// Geometric product (needs Alg closed under products)
    constexpr Multivector &operator*=(const Multivector &o) { *this = *this * o; return *this; }

    friend constexpr Multivector operator+(Multivector a, const Multivector &b) { return a += b; }
    friend constexpr Multivector operator-(Multivector a, const Multivector &b) { return a -= b; }
    friend constexpr Multivector operator*(Multivector a, double s) { return a *= s; }
    friend constexpr Multivector operator*(double s, Multivector a) { return a *= s; }
    friend constexpr Multivector operator/(Multivector a, double s) { return a /= s; }
    /// Product table, built once at compile time: for each pair (i, j) the target channel and the sign
    struct ProductTable {
        int idx[N][N];
        int sgn[N][N];
        constexpr ProductTable() : idx(), sgn() {
            for (int i = 0; i < N; i++) {
                for (int j = 0; j < N; j++) {
                    auto pr = blade_product(Alg::blades[i], Alg::blades[j], Alg::p, Alg::q);
                    idx[i][j] = Alg::index_of(pr.mask);
                    sgn[i][j] = pr.sign;
                }
            }
        }
    };
    static constexpr ProductTable table{};
    friend constexpr Multivector operator*(const Multivector &a, const Multivector &b) {
        Multivector r;
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) r.c[table.idx[i][j]] += table.sgn[i][j] * a.c[i] * b.c[j];
        }
        return r;
    }
    friend std::ostream &operator<<(std::ostream &o, const Multivector &m) {
        o << "(";
        for (int i = 0; i < N; i++) o << (i ? ", " : "") << m.c[i];
        return o << ")";
    }
};

/// Sum of squares of the channels: for Even13/Even30 this is <X^dagger X>_0, the norm used for tree adaptivity
template <class Alg> constexpr double norm2(const Multivector<Alg> &m) {
    double s = 0.0;
    for (int i = 0; i < Alg::N; i++) s += m.c[i] * m.c[i];
    return s;
}

/// Sign of each blade under the Hermitian conjugate, built once at compile time (a per-call blade_product loop was 9 % of the run time)
template <class Alg> struct ConjTable {
    int sgn[Alg::N];
    constexpr ConjTable() : sgn() {
        for (int i = 0; i < Alg::N; i++) {
            unsigned b = Alg::blades[i];
            int g = 0;
            for (unsigned t = b; t; t &= (t - 1)) g++;
            int sg = ((g * (g - 1) / 2) % 2 == 0) ? 1 : -1; // reversion
            if (Alg::p >= 1 and Alg::q >= 1) { // gamma_0 sandwich only in Cl(1,3); Cl(3,0): Hermitian conjugate = reversion
                auto l = blade_product(0b1u, b, Alg::p, Alg::q);
                auto rr = blade_product(l.mask, 0b1u, Alg::p, Alg::q);
                sg *= l.sign * rr.sign;
            }
            sgn[i] = sg;
        }
    }
};
template <class Alg> inline constexpr ConjTable<Alg> conj_table{};

/// Hermitian conjugate: reversion, followed by the gamma_0 sandwich when the algebra has a time-like generator
/// (Cl(1,3): X^dagger = g0 reverse(X) g0). Then conj(Psi)*Psi has scalar part = sum of squares of the channels.
template <class Alg> constexpr Multivector<Alg> conj(const Multivector<Alg> &m) {
    Multivector<Alg> r;
    for (int i = 0; i < Alg::N; i++) r.c[i] = conj_table<Alg>.sgn[i] * m.c[i];
    return r;
}

template <class Alg> inline double abs(const Multivector<Alg> &m) { return std::sqrt(norm2(m)); }

/// True when only the scalar blade is non-zero (a real number in disguise): products with it are plain scalings
template <class Alg> constexpr bool is_scalar_only(const Multivector<Alg> &m) {
    for (int i = 1; i < Alg::N; i++)
        if (m.c[i] != 0.0) return false;
    return true;
}

using Biquaternion = Multivector<Even13>; // Dirac-Hestenes spinor, 8 real channels
using Quaternion = Multivector<Even30>;   // Pauli spinor, 4 real channels

} // namespace mv
} // namespace mrcpp

// Eigen needs to know that Multivector is a (non-complex, non-commutative) scalar that mixes with double
namespace Eigen {
template <class Alg> struct NumTraits<mrcpp::mv::Multivector<Alg>> : NumTraits<double> {
    typedef mrcpp::mv::Multivector<Alg> Literal;
    typedef double Real;
    typedef mrcpp::mv::Multivector<Alg> NonInteger;
    typedef mrcpp::mv::Multivector<Alg> Nested;
    enum { IsComplex = 0, IsInteger = 0, IsSigned = 1, RequireInitialization = 0, ReadCost = Alg::N, AddCost = Alg::N, MulCost = Alg::N * Alg::N };
};
template <class Alg, typename BinaryOp> struct ScalarBinaryOpTraits<mrcpp::mv::Multivector<Alg>, double, BinaryOp> { typedef mrcpp::mv::Multivector<Alg> ReturnType; };
template <class Alg, typename BinaryOp> struct ScalarBinaryOpTraits<double, mrcpp::mv::Multivector<Alg>, BinaryOp> { typedef mrcpp::mv::Multivector<Alg> ReturnType; };
} // namespace Eigen
