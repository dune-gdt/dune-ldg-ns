// This file is part of the dune-ldg-ns project:
//   https://github.com/dune-gdt/dune-ldg-ns
// Copyright 2026 dune-ldg-ns developers and contributors. All rights reserved.
// License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
//      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
//          with "runtime exception" (http://www.dune-project.org/license.html)
// Authors:
//   René Fritze (2026)

#ifndef DUNE_LDG_NS_TESTCASES_ETHIER_STEINMAN_HH
#define DUNE_LDG_NS_TESTCASES_ETHIER_STEINMAN_HH

#include <cmath>

#include <dune/ldg-ns/testcases/interface.hh>

namespace Dune {
namespace GDT {
namespace NavierStokes {


/**
 * \brief Steady variant of the Ethier--Steinman (Beltrami) flow, a fully three-dimensional exact solution on [-1, 1]^3
 *        (Ethier, Steinman 1994), a = pi/4, b = pi/2:
 *
 *   u = -a (e^{ax} sin(ay + bz) + e^{az} cos(ax + by)),   v, w by cyclic permutation of (x, y, z),
 *   p = -|u|^2 / 2.
 *
 * The original flow decays like exp(-nu b^2 t) without a force. As -Delta u = b^2 u and (u . grad) u = -grad p, the
 * force f = nu b^2 u makes the initial state a steady solution. The exact velocity is imposed weakly on the whole
 * boundary.
 */
template <class GV>
class SteadyEthierSteinmanProblem : public ProblemInterface<GV>
{
  using BaseType = ProblemInterface<GV>;

public:
  using BaseType::d;
  using typename BaseType::BoundaryInfoType;
  using typename BaseType::DomainType;
  using typename BaseType::ScalarLambdaType;
  using typename BaseType::VectorLambdaType;
  using typename BaseType::VelocityValueType;

  static_assert(d == 3, "Ethier--Steinman flow is a 3D problem!");

  explicit SteadyEthierSteinmanProblem(const double viscosity = 1.)
    : nu_(viscosity)
    , boundary_info_([](const auto& /*x*/) { return BoundaryKind::dirichlet; })
  {
  }

  std::string name() const final
  {
    return "ethier_steinman_steady";
  }

  double viscosity() const final
  {
    return nu_;
  }

  const BoundaryInfoType& boundary_info() const final
  {
    return boundary_info_;
  }

  VectorLambdaType dirichlet() const final
  {
    return exact_velocity();
  }

  bool has_exact_solution() const final
  {
    return true;
  }

  bool pure_dirichlet() const final
  {
    return true;
  }

  static DomainType lower_left()
  {
    return DomainType(-1.);
  }

  static DomainType upper_right()
  {
    return DomainType(1.);
  }

  VectorLambdaType force() const final
  {
    const double nu = nu_;
    return [nu](const DomainType& x, const double /*t*/) {
      auto f = velocity(x);
      f *= nu * b * b;
      return f;
    };
  }

  VectorLambdaType initial_velocity() const final
  {
    return [](const DomainType& /*x*/, const double /*t*/) { return VelocityValueType(0.); };
  }

  VectorLambdaType exact_velocity() const final
  {
    return [](const DomainType& x, const double /*t*/) { return velocity(x); };
  }

  ScalarLambdaType exact_pressure() const final
  {
    return [](const DomainType& x, const double /*t*/) { return -0.5 * velocity(x).two_norm2(); };
  }

private:
  static constexpr double a = M_PI / 4.;
  static constexpr double b = M_PI / 2.;

  static VelocityValueType velocity(const DomainType& x)
  {
    VelocityValueType u;
    for (size_t ii = 0; ii < 3; ++ii) {
      const double x0 = x[ii];
      const double x1 = x[(ii + 1) % 3];
      const double x2 = x[(ii + 2) % 3];
      u[ii] = -a * (std::exp(a * x0) * std::sin(a * x1 + b * x2) + std::exp(a * x2) * std::cos(a * x0 + b * x1));
    }
    return u;
  }

  const double nu_;
  const BoundaryInfoType boundary_info_;
}; // class SteadyEthierSteinmanProblem


} // namespace NavierStokes
} // namespace GDT
} // namespace Dune

#endif // DUNE_LDG_NS_TESTCASES_ETHIER_STEINMAN_HH
