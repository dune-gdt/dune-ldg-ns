// This file is part of the dune-ldg-ns project:
//   https://github.com/dune-gdt/dune-ldg-ns
// Copyright 2026 dune-ldg-ns developers and contributors. All rights reserved.
// License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
//      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
//          with "runtime exception" (http://www.dune-project.org/license.html)
// Authors:
//   René Fritze (2026)

#ifndef DUNE_LDG_NS_TESTCASES_MANUFACTURED_OUTFLOW_HH
#define DUNE_LDG_NS_TESTCASES_MANUFACTURED_OUTFLOW_HH

#include <cmath>

#include <dune/ldg-ns/testcases/interface.hh>

namespace Dune {
namespace GDT {
namespace NavierStokes {


/**
 * \brief Steady manufactured solution on [0, 1]^2 with a do-nothing outflow boundary at x = 1:
 *
 *   u = 1 + c sin(pi x) sin(2 pi y),   v = -c/2 cos(pi x) (1 - cos(2 pi y)),   p = nu u_x + cos(pi x / 2) cos(pi y),
 *
 * with c = 1/2. It fulfills nu d_n u - p n = 0 at x = 1, where u = 1, i.e. there is no backflow. The exact velocity is
 * imposed weakly on the rest of the boundary. The pressure is determined without a mean value constraint. The wall y =
 * 0 is impermeable (v = 0), as body_force() assumes.
 */
template <class GV>
class ManufacturedOutflowProblem : public ProblemInterface<GV>
{
  using BaseType = ProblemInterface<GV>;

public:
  using BaseType::d;
  using typename BaseType::BoundaryInfoType;
  using typename BaseType::DomainType;
  using typename BaseType::ScalarLambdaType;
  using typename BaseType::VectorLambdaType;
  using typename BaseType::VelocityValueType;

  static_assert(d == 2, "This is a 2D problem!");

  explicit ManufacturedOutflowProblem(const double viscosity = 0.05)
    : nu_(viscosity)
    , boundary_info_([](const auto& x) { return x[0] > 1. - 1e-10 ? BoundaryKind::outflow : BoundaryKind::dirichlet; })
  {
  }

  std::string name() const final
  {
    return "manufactured_outflow";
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
    return false;
  }

  static DomainType lower_left()
  {
    return DomainType(0.);
  }

  static DomainType upper_right()
  {
    return DomainType(1.);
  }

  VectorLambdaType force() const final
  {
    const double nu = nu_;
    return [nu](const DomainType& x, const double /*t*/) {
      const double sin_x = std::sin(M_PI * x[0]);
      const double cos_x = std::cos(M_PI * x[0]);
      const double sin_y = std::sin(2. * M_PI * x[1]);
      const double cos_y = std::cos(2. * M_PI * x[1]);
      const double u = 1. + c * sin_x * sin_y;
      const double v = -0.5 * c * cos_x * (1. - cos_y);
      const double u_x = M_PI * c * cos_x * sin_y;
      const double u_y = 2. * M_PI * c * sin_x * cos_y;
      const double v_x = 0.5 * M_PI * c * sin_x * (1. - cos_y);
      const double v_y = -u_x;
      const double minus_laplace_u = 5. * M_PI * M_PI * c * sin_x * sin_y;
      const double minus_laplace_v = -0.5 * M_PI * M_PI * c * cos_x * (1. - 5. * cos_y);
      const double p_x =
          -nu * M_PI * M_PI * c * sin_x * sin_y - 0.5 * M_PI * std::sin(0.5 * M_PI * x[0]) * std::cos(M_PI * x[1]);
      const double p_y =
          2. * nu * M_PI * M_PI * c * cos_x * cos_y - M_PI * std::cos(0.5 * M_PI * x[0]) * std::sin(M_PI * x[1]);
      return VelocityValueType{nu * minus_laplace_u + u * u_x + v * u_y + p_x,
                               nu * minus_laplace_v + u * v_x + v * v_y + p_y};
    };
  }

  VectorLambdaType initial_velocity() const final
  {
    return [](const DomainType& /*x*/, const double /*t*/) { return VelocityValueType(0.); };
  }

  VectorLambdaType exact_velocity() const final
  {
    return [](const DomainType& x, const double /*t*/) {
      return VelocityValueType{1. + c * std::sin(M_PI * x[0]) * std::sin(2. * M_PI * x[1]),
                               -0.5 * c * std::cos(M_PI * x[0]) * (1. - std::cos(2. * M_PI * x[1]))};
    };
  }

  ScalarLambdaType exact_pressure() const final
  {
    const double nu = nu_;
    return [nu](const DomainType& x, const double /*t*/) {
      return nu * M_PI * c * std::cos(M_PI * x[0]) * std::sin(2. * M_PI * x[1])
             + std::cos(0.5 * M_PI * x[0]) * std::cos(M_PI * x[1]);
    };
  }

  /// \brief The exact force int (p n - nu d_n u) ds on the wall y = 0, cf. body_force().
  VelocityValueType exact_wall_force() const
  {
    return {4. * nu_ * c, -2. / M_PI};
  }

  static bool on_wall(const DomainType& x)
  {
    return x[1] < 1e-10;
  }

private:
  static constexpr double c = 0.5;

  const double nu_;
  const BoundaryInfoType boundary_info_;
}; // class ManufacturedOutflowProblem


} // namespace NavierStokes
} // namespace GDT
} // namespace Dune

#endif // DUNE_LDG_NS_TESTCASES_MANUFACTURED_OUTFLOW_HH
