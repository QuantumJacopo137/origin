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

#include "MRCPP/mrcpp_declarations.h"
#include "mv/Multivector.h"

#include <complex>
#include <cstddef>
#include <new>
#include <type_traits>

namespace mrcpp {

/** @brief True for the two scalar coefficient types double and ComplexDouble.
 *
 * @details Some FunctionTree members only make sense for scalar coefficients (Real/Imag split, ascii I/O, pow).
 * Their bodies are guarded with `if constexpr (is_scalar_coef_v<T>)` so that FunctionTree<D, Multivector> still instantiates.
 */
template <typename T> inline constexpr bool is_scalar_coef_v = std::is_same_v<T, double> or std::is_same_v<T, std::complex<double>>;

/** @brief Squared magnitude of a coefficient. Same value as std::norm for double (x*x) and ComplexDouble. */
inline double sqnorm(double x) { return x * x; }
inline double sqnorm(const std::complex<double> &z) { return std::norm(z); }
template <class Alg> inline double sqnorm(const mv::Multivector<Alg> &m) { return mv::norm2(m); }

/** @brief Coefficient array allocation. double: new double[n] (unchanged, uninitialized). ComplexDouble and multivectors: raw memory, NOT zero-filled, so that a fresh
 * 2048-node chunk (up to 512 MiB) does not become resident before it is used. Pair with coef_delete. */
template <typename T> inline T *coef_new(size_t n) {
    if constexpr (std::is_same_v<T, double>) return new T[n]; // already uninitialized
    else return static_cast<T *>(::operator new(n * sizeof(T)));
}
template <typename T> inline void coef_delete(T *p) {
    if constexpr (std::is_same_v<T, double>) delete[] p;
    else ::operator delete(p);
}

} // namespace mrcpp
