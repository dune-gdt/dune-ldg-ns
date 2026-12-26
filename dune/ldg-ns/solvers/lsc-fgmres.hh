// This file is part of the dune-ldg-ns project:
//   https://github.com/dune-gdt/dune-ldg-ns
// Copyright 2026 dune-ldg-ns developers and contributors. All rights reserved.
// License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
//      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
//          with "runtime exception" (http://www.dune-project.org/license.html)
// Authors:
//   René Fritze (2026)

/**
 * \file  lsc-fgmres.hh
 * \brief Block-preconditioned FGMRES for the saddle point systems of time-dependent 3D problems (doc/design.md,
 * Sec. 4.4).
 */
#ifndef DUNE_LDG_NS_SOLVERS_LSC_FGMRES_HH
#define DUNE_LDG_NS_SOLVERS_LSC_FGMRES_HH

#include <array>
#include <cmath>
#include <memory>
#include <vector>

#include <tbb/parallel_for.h>

#include <dune/xt/common/disable_warnings.hh>
#include <Eigen/Dense>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>
#if HAVE_SUITESPARSE_CHOLMOD
#  include <Eigen/CholmodSupport>
#endif
#include <dune/xt/common/reenable_warnings.hh>

#include <dune/common/exceptions.hh>

namespace Dune::GDT::NavierStokes {


/**
 * \brief Solves [K B^T; B 0] [u; q] = [r_u; r_p], where K consists of d copies of one scalar matrix.
 *
 * FGMRES is preconditioned from the right with the block triangular matrix [K B^T; 0 -S], where
 *  - S = B K^{-1} B^T is replaced by the least-squares commutator (LSC, "BFBt") approximation
 *    S^{-1} = S_0^{-1} (B M^{-1} K M^{-1} B^T) S_0^{-1}, S_0 = B M^{-1} B^T. It only needs K itself, takes the
 * convection into account and is exact for K = a M, i.e. for small time steps. S_0 does not depend on time and is
 * factorized once.
 *  - K^{-1} is replaced by a few iterations of BiCGSTAB, preconditioned with the inverse of the element blocks of K.
 * This is cheap as long as the mass matrix dominates, i.e. for moderate Courant numbers. The components are solved in
 *    parallel.
 *
 * Meant for time-dependent problems with an outflow boundary: S_0 is singular if the pressure is only determined up to
 * a constant.
 */
template <size_t d>
class LscFgmres
{
public:
  using SparseType = ::Eigen::SparseMatrix<double, ::Eigen::RowMajor>;
  using VectorType = ::Eigen::VectorXd;

  struct Options
  {
    double tolerance = 1e-8; //!< relative residual
    size_t max_iterations = 200;
    size_t restart = 50;
    double velocity_tolerance = 1e-2; //!< relative residual of the inner velocity solves
    size_t max_velocity_iterations = 50;
  };

  /// \brief Keeps references to the matrices, which have to outlive the solver.
  LscFgmres(const std::array<SparseType, d>& divergence, const SparseType& inverse_mass, const Options& options)
    : divergence_(divergence)
    , inverse_mass_(inverse_mass)
    , options_(options)
    , N_(divergence[0].cols())
    , P_(divergence[0].rows())
  {
    SparseType S_0(P_, P_);
    for (size_t jj = 0; jj < d; ++jj) {
      gradient_[jj] = divergence_[jj].transpose();
      const SparseType Minv_Bt = inverse_mass_ * gradient_[jj];
      S_0 += SparseType(divergence_[jj] * Minv_Bt);
    }
    pressure_laplace_.compute(::Eigen::SparseMatrix<double>(S_0));
    DUNE_THROW_IF(pressure_laplace_.info() != ::Eigen::Success,
                  Dune::MathError,
                  "Could not factorize B M^{-1} B^T, is there no outflow boundary?");
  }

  size_t last_iterations() const
  {
    return last_iterations_;
  }

  /// \brief x = (u, q) holds the initial guess on entry and the solution on exit.
  void solve(const SparseType& K, const VectorType& rhs, VectorType& x)
  {
    update_block_jacobi(K);
    last_iterations_ = 0;
    const double target = options_.tolerance * rhs.norm();
    const size_t m = options_.restart;
    VectorType residual;
    double norm = 0.;
    const auto update_residual = [&]() {
      residual = rhs - apply(K, x);
      norm = residual.norm();
      DUNE_THROW_IF(!std::isfinite(norm), Dune::MathError, "FGMRES broke down, the residual is not finite!");
    };
    update_residual();
    while (norm > target) {
      std::vector<VectorType> V = {residual / norm};
      std::vector<VectorType> Z;
      ::Eigen::MatrixXd H = ::Eigen::MatrixXd::Zero(m + 1, m);
      VectorType g = VectorType::Zero(m + 1);
      std::vector<::Eigen::JacobiRotation<double>> rotations;
      g[0] = norm;
      size_t kk = 0;
      while (kk < m && std::abs(g[kk]) > target) {
        DUNE_THROW_IF(last_iterations_ >= options_.max_iterations,
                      Dune::MathError,
                      "FGMRES did not converge in " << options_.max_iterations << " iterations, relative residual "
                                                    << std::abs(g[kk]) / rhs.norm() << "!");
        ++last_iterations_;
        Z.push_back(precondition(K, V[kk]));
        VectorType w = apply(K, Z[kk]);
        const double scale = w.norm();
        for (size_t ii = 0; ii <= kk; ++ii) {
          H(ii, kk) = V[ii].dot(w);
          w -= H(ii, kk) * V[ii];
        }
        H(kk + 1, kk) = w.norm();
        const bool breakdown = !(H(kk + 1, kk) > 1e-14 * scale);
        if (!breakdown)
          V.push_back(w / H(kk + 1, kk));
        for (size_t ii = 0; ii < kk; ++ii)
          H.col(kk).applyOnTheLeft(ii, ii + 1, rotations[ii].adjoint());
        ::Eigen::JacobiRotation<double> rotation;
        rotation.makeGivens(H(kk, kk), H(kk + 1, kk));
        H.col(kk).applyOnTheLeft(kk, kk + 1, rotation.adjoint());
        g.applyOnTheLeft(kk, kk + 1, rotation.adjoint());
        rotations.push_back(rotation);
        ++kk;
        if (breakdown)
          break;
      }
      const VectorType y = H.topLeftCorner(kk, kk).template triangularView<::Eigen::Upper>().solve(g.head(kk));
      for (size_t ii = 0; ii < kk; ++ii)
        x += y[ii] * Z[ii];
      update_residual();
    }
  } // ... solve(...)

private:
#if HAVE_SUITESPARSE_CHOLMOD
  // much faster in 3D
  using CholeskyType = ::Eigen::CholmodSupernodalLLT<::Eigen::SparseMatrix<double>>;
#else
  using CholeskyType = ::Eigen::SimplicialLDLT<::Eigen::SparseMatrix<double>>;
#endif

  VectorType apply(const SparseType& K, const VectorType& x) const
  {
    VectorType result = VectorType::Zero(d * N_ + P_);
    std::array<VectorType, d> divergence;
    tbb::parallel_for(size_t(0), d, [&](const size_t cc) {
      const auto u = x.segment(cc * N_, N_);
      result.segment(cc * N_, N_) = K * u + gradient_[cc] * x.tail(P_);
      divergence[cc] = divergence_[cc] * u;
    });
    for (const auto& part : divergence)
      result.tail(P_) += part;
    return result;
  }

  VectorType precondition(const SparseType& K, const VectorType& r) const
  {
    VectorType z(d * N_ + P_);
    // pressure
    const VectorType q = pressure_laplace_.solve(r.tail(P_));
    std::array<VectorType, d> parts;
    tbb::parallel_for(size_t(0), d, [&](const size_t cc) {
      const VectorType u = inverse_mass_ * (gradient_[cc] * q);
      parts[cc] = divergence_[cc] * (inverse_mass_ * (K * u));
    });
    VectorType s = VectorType::Zero(P_);
    for (const auto& part : parts)
      s += part;
    z.tail(P_) = -pressure_laplace_.solve(s);
    // velocity
    tbb::parallel_for(size_t(0), d, [&](const size_t cc) {
      const VectorType rhs = r.segment(cc * N_, N_) - gradient_[cc] * z.tail(P_);
      z.segment(cc * N_, N_) = solve_velocity(K, rhs);
    });
    return z;
  }

  /// \brief BiCGSTAB with the block Jacobi preconditioner. Only has to be a rough approximation.
  VectorType solve_velocity(const SparseType& K, const VectorType& rhs) const
  {
    VectorType x = VectorType::Zero(N_);
    VectorType r = rhs;
    const VectorType r_0 = r;
    VectorType p = r;
    double rho = r_0.dot(r);
    const double target = options_.velocity_tolerance * rhs.norm();
    for (size_t kk = 0; kk < options_.max_velocity_iterations && r.norm() > target; ++kk) {
      const VectorType p_hat = block_jacobi_ * p;
      const VectorType v = K * p_hat;
      const double alpha = rho / r_0.dot(v);
      const VectorType s = r - alpha * v;
      const VectorType s_hat = block_jacobi_ * s;
      const VectorType t = K * s_hat;
      const double tt = t.squaredNorm();
      const double omega = tt > 0. ? t.dot(s) / tt : 0.;
      const VectorType x_new = x + alpha * p_hat + omega * s_hat;
      if (!x_new.allFinite())
        break; // breakdown, the last iterate is good enough for a preconditioner
      x = x_new;
      r = s - omega * t;
      const double rho_new = r_0.dot(r);
      p = r + (rho_new / rho) * (alpha / omega) * (p - omega * v);
      rho = rho_new;
    }
    // never return zero, the preconditioner has to be regular
    return x.squaredNorm() > 0. ? x : VectorType(block_jacobi_ * rhs);
  } // ... solve_velocity(...)

  /// \brief Inverts the element blocks of K, which are the dense blocks of the inverse mass matrix.
  void update_block_jacobi(const SparseType& K)
  {
    block_jacobi_ = inverse_mass_;
    ::Eigen::MatrixXd block;
    ::Eigen::Index row = 0;
    while (row < inverse_mass_.rows()) {
      const auto begin = inverse_mass_.outerIndexPtr()[row];
      const auto size = inverse_mass_.outerIndexPtr()[row + 1] - begin;
      DUNE_THROW_IF(inverse_mass_.innerIndexPtr()[begin] != row,
                    Dune::InvalidStateException,
                    "The DoFs of an element have to be consecutive!");
      block.setZero(size, size);
      for (::Eigen::Index ii = 0; ii < size; ++ii)
        for (typename SparseType::InnerIterator it(K, row + ii); it; ++it)
          if (it.col() >= row && it.col() < row + size)
            block(ii, it.col() - row) = it.value();
      const ::Eigen::MatrixXd inverse = block.inverse();
      for (::Eigen::Index ii = 0; ii < size; ++ii)
        for (::Eigen::Index jj = 0; jj < size; ++jj)
          block_jacobi_.valuePtr()[inverse_mass_.outerIndexPtr()[row + ii] + jj] = inverse(ii, jj);
      row += size;
    }
  } // ... update_block_jacobi(...)

  const std::array<SparseType, d>& divergence_;
  const SparseType& inverse_mass_;
  const Options options_;
  const size_t N_;
  const size_t P_;
  std::array<SparseType, d> gradient_; //!< B^T
  CholeskyType pressure_laplace_;
  SparseType block_jacobi_;
  size_t last_iterations_ = 0;
}; // class LscFgmres


} // namespace Dune::GDT::NavierStokes

#endif // DUNE_LDG_NS_SOLVERS_LSC_FGMRES_HH
