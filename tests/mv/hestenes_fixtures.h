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

// Shared fixtures of the Hestenes tests: smooth random spinors (all 8 channels non-zero) and the standard MRA.
#include "core/InterpolatingBasis.h"
#include "functions/AnalyticFunction.h"
#include "trees/BoundingBox.h"
#include "trees/MultiResolutionAnalysis.h"
#include "mv_test_utils.h"

#include <array>
#include <complex>
#include <random>

namespace hs_fix {
using namespace mv_test;

// Smooth random spinor: every channel is a Gaussian with its own centre, width and amplitude (all 8 channels non-zero)
struct RandSpinor {
    std::array<double, 8> amp, a;
    std::array<std::array<double, 3>, 8> ctr;
    explicit RandSpinor(unsigned seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> u(-1.0, 1.0);
        for (int ch = 0; ch < 8; ch++) {
            amp[ch] = u(rng);
            a[ch] = 0.8 + 0.6 * std::abs(u(rng));
            for (int d = 0; d < 3; d++) ctr[ch][d] = 0.4 * u(rng);
        }
    }
    BQ operator()(const Coord<3> &r) const {
        BQ x;
        for (int ch = 0; ch < 8; ch++) {
            double r2 = 0.0;
            for (int d = 0; d < 3; d++) r2 += (r[d] - ctr[ch][d]) * (r[d] - ctr[ch][d]);
            x[ch] = amp[ch] * std::exp(-a[ch] * r2);
        }
        return x;
    }
};

inline const double prec = 1.0e-4;

/// Ratio f/g of the point-nucleus Dirac 1s (lower = i f sigma.r_hat chi, upper = g chi, Dirac-Pauli representation): kappa = sqrt((1 - gamma)/(1 + gamma)), gamma = sqrt(1 - (Z/c)^2).
/// Non-relativistic check: lower = (sigma.p / 2c) upper = i (Z g / 2c) sigma.r_hat chi, so kappa -> Z/(2c) > 0.
inline double dirac_1s_kappa(double Z) {
    const double gam = std::sqrt(1.0 - (Z / c_light) * (Z / c_light));
    return std::sqrt((1.0 - gam) / (1.0 + gam));
}

/// Dirac column of the 1s state with m_j = +1/2 and the radial shape exp(-Z r) in both components (the Yvon-Takabayasi angle only depends on the ratio f/g)
inline std::array<std::complex<double>, 4> dirac_1s_column(double Z, const Coord<3> &r) {
    using Cx = std::complex<double>;
    const double rr = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    const double g = std::exp(-Z * rr), f = dirac_1s_kappa(Z) * g;
    const Cx up = (rr > 1.0e-14) ? Cx(r[2] / rr, 0.0) : Cx(0.0, 0.0);          // (sigma.r_hat chi)_up   = cos(theta)
    const Cx dn = (rr > 1.0e-14) ? Cx(r[0] / rr, r[1] / rr) : Cx(0.0, 0.0);    // (sigma.r_hat chi)_down = sin(theta) e^{i phi}
    return {Cx(g, 0.0), Cx(0.0, 0.0), Cx(0.0, 1.0) * f * up, Cx(0.0, 1.0) * f * dn};
}

inline MultiResolutionAnalysis<3> *make_mra() {
    BoundingBox<3> box(-4, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(7);
    return new MultiResolutionAnalysis<3>(box, basis, 25);
}

} // namespace hs_fix
