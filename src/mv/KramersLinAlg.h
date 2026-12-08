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

/** @file KramersLinAlg.h
 *  @brief N-pair Kramers-restricted orbital linear algebra for Dirac-Hestenes spinors (theory_hestenes.md section 6).
 *
 * @details One representative U_a per occupied Kramers pair; the partner T U_a is never stored. With
 *   z_ab = int h(U_a, Y_b),  w_ab = int h(T U_a, Y_b)
 * the 2x2 block of the pair (a, b) in the expanded basis (U_1, T U_1, U_2, T U_2, ...) is [[z, -w*], [w, z*]].
 * New representatives are U'_j = sum_b U_b [c_bj]_J + (T U_b) [d_bj]_J, with (c_bj, d_bj) = (C(2b, j), C(2b+1, j)).
 * All steps are right-sided (complex scalars act on the right through J).
 */

#include "mv/ChannelCalculators.h"
#include "mv/hestenes.h"
#include "trees/FunctionTree.h"
#include "trees/MWNode.h"
#include "trees/TreeIterator.h"
#include "utils/Printer.h"

#include <Eigen/Dense>

#include <algorithm>
#include <complex>
#include <memory>
#include <vector>

namespace mrcpp {
namespace mv {

using BTree = FunctionTree<3, Biquaternion>;

/// z = int h(X, Y), w = int h(T X, Y) over the common nodes of two compressed trees (same loop as dot(): scaling basis orthonormal)
struct ZW {
    std::complex<double> z, w;
};
template <class Pk = hestenes::HestenesPacking> inline ZW hdot(BTree &X, BTree &Y) {
    double sz[2] = {0.0, 0.0}, sw[2] = {0.0, 0.0}; // (real, imaginary) of z and w
    const SignedPerm<8> *P[4] = {&Pk::id_perm, &Pk::i_perm, &Pk::T_perm, &Pk::TJ_perm};
    TreeIterator<3, Biquaternion> it(X);
    it.setReturnGenNodes(false);
    while (it.next()) {
        MWNode<3, Biquaternion> &nx = it.getNode();
        if (not nx.hasCoefs()) continue;
        MWNode<3, Biquaternion> *ny = Y.findNode(nx.getNodeIndex());
        if (ny == nullptr or not ny->hasCoefs()) continue;
        if (ny->isGenNode()) continue;
        const int start = nx.isRootNode() ? 0 : nx.getKp1_d();
        const int n = nx.getNCoefs();
        const Biquaternion *a = nx.getCoefs();
        const Biquaternion *b = ny->getCoefs();
        double s[4] = {0.0, 0.0, 0.0, 0.0};
        for (int j = start; j < n; j++) {
            for (int p = 0; p < 4; p++) {
                double t = 0.0;
                for (int ch = 0; ch < 8; ch++) t += P[p]->sign[ch] * a[j][ch] * b[j][P[p]->idx[ch]];
                s[p] += t;
            }
        }
        sz[0] += s[0]; sz[1] += s[1]; sw[0] += s[2]; sw[1] += s[3];
    }
    return {{sz[0], sz[1]}, {sw[0], sw[1]}};
}

/// Expanded (2N x 2N) matrix from the quaternion blocks z_ab, w_ab (N x N each); interleaved order (U_1, T U_1, U_2, T U_2, ...)
inline Eigen::MatrixXcd expand_blocks(const Eigen::MatrixXcd &Z, const Eigen::MatrixXcd &W) {
    const int N = static_cast<int>(Z.rows());
    Eigen::MatrixXcd E(2 * N, 2 * N);
    for (int a = 0; a < N; a++)
        for (int b = 0; b < N; b++) {
            E(2 * a, 2 * b) = Z(a, b);
            E(2 * a, 2 * b + 1) = -std::conj(W(a, b));
            E(2 * a + 1, 2 * b) = W(a, b);
            E(2 * a + 1, 2 * b + 1) = std::conj(Z(a, b));
        }
    return E;
}

/// Gram or Fock matrix of the representatives: sandwiches the trees X_a (bra) and Y_b (ket); the result is not symmetrised
template <class Pk = hestenes::HestenesPacking> inline Eigen::MatrixXcd expanded_matrix(const std::vector<BTree *> &X, const std::vector<BTree *> &Y) {
    const int N = static_cast<int>(X.size());
    Eigen::MatrixXcd Z(N, N), W(N, N);
    for (int a = 0; a < N; a++)
        for (int b = 0; b < N; b++) {
            const ZW r = hdot<Pk>(*X[a], *Y[b]);
            Z(a, b) = r.z;
            W(a, b) = r.w;
        }
    return expand_blocks(Z, W);
}

/// Coefficient map of T on expanded columns: (c, d) -> (-d*, c*)
inline Eigen::VectorXcd T_on_coefficients(const Eigen::VectorXcd &v) {
    Eigen::VectorXcd r(v.size());
    for (int b = 0; b < v.size() / 2; b++) {
        r(2 * b) = -std::conj(v(2 * b + 1));
        r(2 * b + 1) = std::conj(v(2 * b));
    }
    return r;
}

/// Symmetric inverse square root of a Hermitian positive definite matrix; reports the smallest eigenvalue
inline Eigen::MatrixXcd inverse_sqrt(const Eigen::MatrixXcd &G, double *smallest = nullptr) {
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(0.5 * (G + G.adjoint()));
    const Eigen::VectorXd &d = es.eigenvalues();
    if (smallest != nullptr) *smallest = d.minCoeff();
    if (d.minCoeff() < 1.0e-10) MSG_ABORT("Gram matrix of the representatives is singular");
    return es.eigenvectors() * d.cwiseSqrt().cwiseInverse().asDiagonal() * es.eigenvectors().adjoint();
}

/** @brief Canonical representatives of a Hermitian, T-symmetric expanded matrix F (2N x 2N).
 *
 * @details Diagonalises F; walks through the eigenvectors in ascending order; takes v if it is not (to 0.1 in norm) in the span of the
 * representatives chosen so far and their partners T v, orthogonalises it against them, and adds it. Its partner is then excluded by
 * construction. This handles degenerate clusters of any even dimension. Returns the coefficient columns C (2N x N) and the energies.
 */
struct Canonical {
    Eigen::MatrixXcd C;
    std::vector<double> eps;
    double worst_partner_residual = 0.0; ///< largest norm of (F v - lambda v) over the chosen vectors, a symmetry check
};
inline Canonical canonicalize(const Eigen::MatrixXcd &F) {
    const int n2 = static_cast<int>(F.rows());
    const int N = n2 / 2;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(0.5 * (F + F.adjoint()));
    std::vector<Eigen::VectorXcd> basis; // orthonormal, T-closed set (representatives and partners)
    Canonical out;
    out.C.resize(n2, N);
    int found = 0;
    for (int p = 0; p < n2 and found < N; p++) {
        Eigen::VectorXcd v = es.eigenvectors().col(p);
        for (int pass = 0; pass < 2; pass++) // twice for numerical orthogonality
            for (const Eigen::VectorXcd &s : basis) v -= s * (s.adjoint() * v)(0, 0);
        if (v.norm() < 0.1) continue;
        v.normalize();
        const Eigen::VectorXcd w = T_on_coefficients(v);
        out.worst_partner_residual = std::max(out.worst_partner_residual, (F * v - es.eigenvalues()(p) * v).norm());
        out.C.col(found) = v;
        out.eps.push_back(es.eigenvalues()(p));
        basis.push_back(v);
        basis.push_back(w);
        found++;
    }
    if (found < N) MSG_ABORT("canonicalize: could not choose one representative per Kramers pair (cluster of odd dimension?)");
    return out;
}

/** @brief out_j = sum_b U_b [c_bj]_J + (T U_b) [d_bj]_J for the columns of C (2N x M); one perm_add per output. */
template <class Pk = hestenes::HestenesPacking> inline void rotate_representatives(double prec, const std::vector<BTree *> &U, const Eigen::MatrixXcd &C, std::vector<std::unique_ptr<BTree>> &out) {
    const int N = static_cast<int>(U.size());
    out.clear();
    for (int j = 0; j < C.cols(); j++) {
        std::vector<PermTerm<Biquaternion>> terms;
        for (int b = 0; b < N; b++) {
            const std::complex<double> c = C(2 * b, j), d = C(2 * b + 1, j);
            if (std::abs(c.real()) > 1e-13) terms.push_back({c.real(), Pk::id_perm, U[b]});
            if (std::abs(c.imag()) > 1e-13) terms.push_back({c.imag(), Pk::i_perm, U[b]});
            if (std::abs(d.real()) > 1e-13) terms.push_back({d.real(), Pk::T_perm, U[b]});
            if (std::abs(d.imag()) > 1e-13) terms.push_back({d.imag(), Pk::TJ_perm, U[b]});
        }
        out.push_back(std::make_unique<BTree>(U[0]->getMRA()));
        perm_add<Biquaternion>(prec, *out.back(), terms);
    }
}

/// Löwdin orthonormalisation of N representatives (restricted conditions S(U_a,U_b) = delta and S(T U_a, U_b) = 0); coefficient columns of the new set
template <class Pk = hestenes::HestenesPacking> inline Eigen::MatrixXcd lowdin_columns(const std::vector<BTree *> &U, double *smallest = nullptr) {
    const Eigen::MatrixXcd G = expanded_matrix<Pk>(U, U);
    const Eigen::MatrixXcd R = inverse_sqrt(G, smallest);
    const int N = static_cast<int>(U.size());
    Eigen::MatrixXcd C(2 * N, N);
    for (int j = 0; j < N; j++) C.col(j) = R.col(2 * j);
    return C;
}

} // namespace mv
} // namespace mrcpp
