// This file is part of the dune-ldg-ns project:
//   https://github.com/dune-gdt/dune-ldg-ns
// Copyright 2026 dune-ldg-ns developers and contributors. All rights reserved.
// License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
//      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
//          with "runtime exception" (http://www.dune-project.org/license.html)
// Authors:
//   René Fritze (2026)

/**
 * Branched 3D vessels: the openings and their flow rates, and the iterative solver for time-dependent 3D problems.
 */
#include "config.h"

#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <dune/common/exceptions.hh>
#include <dune/common/parallel/mpihelper.hh>

#include <dune/xt/grid/gridprovider/cube.hh>
#include <dune/xt/grid/grids.hh>

#include <dune/ldg-ns/functionals/benchmark-quantities.hh>
#include <dune/ldg-ns/operators/ldg-navier-stokes.hh>
#include <dune/ldg-ns/testcases/branched-vessel.hh>
#include <dune/ldg-ns/timestepping/fractional-step-theta.hh>

using namespace Dune;
using namespace Dune::GDT::NavierStokes;

using G = YASP_3D_EQUIDISTANT_OFFSET;
using GV = typename G::LeafGridView;
using DomainType = FieldVector<double, 3>;


namespace {


/// \brief Openings of the box [0, 2] x [0, 1] x [0, 1]: x = 0 is the inlet, x = 2 is free and 30 % leave at y = 1.
std::vector<VesselOpening> openings_of_the_box()
{
  return {{"inlet", {0., 0.5, 0.5}, {-2., 0., 0.}, 0.75, -1.},
          {"branch", {1.5, 1., 0.5}, {0., 1., 0.}, 0.5, 0.3},
          {"outlet", {2., 0.5, 0.5}, {1., 0., 0.}, 0.75}};
}


BranchedVesselProblem<GV> problem_in_the_box()
{
  // starts at rest
  return {openings_of_the_box(), /*viscosity=*/0.02, InflowWaveform{1., 1., {-1.}}, /*profile_exponent=*/4.};
}


} // namespace


GTEST_TEST(BranchedVessel, finds_openings)
{
  const auto problem = problem_in_the_box();
  EXPECT_EQ(problem.opening(DomainType{0., 0.2, 0.7}), 0);
  EXPECT_EQ(problem.opening(DomainType{1.4, 1., 0.3}), 1);
  EXPECT_EQ(problem.opening(DomainType{2., 0.9, 0.1}), 2);
  EXPECT_FALSE(problem.opening(DomainType{0.5, 1., 0.5})); // outside of the radius
  EXPECT_FALSE(problem.opening(DomainType{1.5, 0.99, 0.5})); // not in the plane
}


GTEST_TEST(BranchedVessel, prescribes_the_flow_rate_of_each_opening)
{
  const auto problem = problem_in_the_box();
  const auto velocity = problem.dirichlet();
  const double t = 0.3;
  for (const auto& opening : problem.openings()) {
    // midpoint rule in polar coordinates
    const size_t rings = 200;
    const DomainType tangent = std::abs(opening.normal[2]) < 0.5 ? DomainType{0., 0., 1.} : DomainType{1., 0., 0.};
    double flow_rate = 0.;
    for (size_t ii = 0; ii < rings; ++ii) {
      const double r = (ii + 0.5) / rings * opening.radius;
      DomainType x = opening.center;
      x.axpy(r, tangent);
      flow_rate += (velocity(x, t) * opening.normal) * 2. * M_PI * r * opening.radius / rings;
    }
    EXPECT_NEAR(flow_rate, opening.share.value_or(0.) * problem.flow_rate(t), 1e-4) << opening.name;
  }
  EXPECT_EQ(velocity(DomainType{0.5, 1., 0.5}, t).two_norm(), 0.);
}


GTEST_TEST(BranchedVessel, rejects_invalid_parameters)
{
  auto openings = openings_of_the_box();
  openings[1].radius = 0.;
  EXPECT_THROW(BranchedVesselProblem<GV>(openings, 1., {}), Dune::RangeError);
  openings = openings_of_the_box();
  openings.pop_back(); // no free outflow left
  EXPECT_THROW(BranchedVesselProblem<GV>(openings, 1., {}), Dune::RangeError);
}


class LscFgmresTest : public ::testing::TestWithParam<int>
{};


GTEST_TEST(LscFgmres, rejects_pure_dirichlet_problems)
{
  const auto problem = problem_in_the_box();
  const auto grid = XT::Grid::make_cube_grid<G>(DomainType(0.), DomainType{2., 1., 1.}, {2, 1, 1});
  const auto grid_view = grid.leaf_view();
  LdgOptions<3> options;
  options.velocity_order = 1;
  options.pressure_order = 0;
  const LdgNavierStokesOperator<GV> op(grid_view, problem.boundary_info(), problem.viscosity(), options);
  TimeStepperOptions stepper_options;
  stepper_options.linear_solver.type = "fgmres";
  stepper_options.linear_solver.mean_pressure_constraint = true;
  EXPECT_THROW(NavierStokesTimeStepper<GV>(op, problem.force_function(), problem.dirichlet_function(), stepper_options),
               Dune::NotImplemented);
}


/// \brief The iterations must not depend on the units of the right hand side.
GTEST_TEST(LscFgmres, is_invariant_to_scaling)
{
  const auto problem = problem_in_the_box();
  const auto grid = XT::Grid::make_cube_grid<G>(DomainType(0.), DomainType{2., 1., 1.}, {2, 1, 1});
  const auto grid_view = grid.leaf_view();
  LdgOptions<3> options;
  options.velocity_order = 1;
  options.pressure_order = 0;
  const LdgNavierStokesOperator<GV> op(grid_view, problem.boundary_info(), problem.viscosity(), options);
  using Solver = LscFgmres<3>;
  typename Solver::Options solver_options;
  solver_options.tolerance = 1e-10;
  Solver solver(op.divergences(), op.inverse_mass(), solver_options);
  const typename Solver::SparseType K = op.mass() + 0.1 * op.viscous();
  const auto size = op.num_velocity_dofs() + op.num_pressure_dofs();
  const typename Solver::VectorType rhs = Solver::VectorType::LinSpaced(size, -1., 2.);
  typename Solver::VectorType x = Solver::VectorType::Zero(size);
  solver.solve(K, rhs, x);
  const auto iterations = solver.last_iterations();
  EXPECT_GT(iterations, 0);
  for (const double factor : {1e-20, 1e20}) {
    typename Solver::VectorType x_scaled = Solver::VectorType::Zero(size);
    solver.solve(K, factor * rhs, x_scaled);
    EXPECT_EQ(solver.last_iterations(), iterations);
    EXPECT_LT((x_scaled / factor - x).norm(), 1e-8 * x.norm());
  }
  typename Solver::VectorType x_invalid = Solver::VectorType::Constant(size, std::numeric_limits<double>::quiet_NaN());
  EXPECT_THROW(solver.solve(K, rhs, x_invalid), Dune::MathError);
}


/// \brief The iterative solver has to yield the same flow as the direct one.
TEST_P(LscFgmresTest, agrees_with_direct_solver)
{
  const int k = GetParam();
  const auto problem = problem_in_the_box();
  const auto grid = XT::Grid::make_cube_grid<G>(DomainType(0.), DomainType{2., 1., 1.}, {4, 2, 2});
  const auto grid_view = grid.leaf_view();
  LdgOptions<3> options;
  options.velocity_order = k;
  options.pressure_order = k - 1;
  const LdgNavierStokesOperator<GV> op(grid_view, problem.boundary_info(), problem.viscosity(), options);
  const auto run = [&](const std::string& solver) {
    TimeStepperOptions stepper_options;
    stepper_options.linear_solver.type = solver;
    stepper_options.linear_solver.tolerance = 1e-11;
    stepper_options.picard_tolerance = 1e-9;
    NavierStokesTimeStepper<GV> stepper(op, problem.force_function(), problem.dirichlet_function(), stepper_options);
    stepper.step(0.1);
    stepper.step(0.1);
    if (solver == "fgmres") {
      EXPECT_GT(stepper.last_linear_iterations(), 0);
      EXPECT_LT(stepper.last_linear_iterations(), 30);
    } else {
      EXPECT_EQ(stepper.last_linear_iterations(), 0);
    }
    return std::make_pair(stepper.velocity(), stepper.pressure_multiplier());
  };
  const auto [u, p] = run("sparselu");
  const auto [u_iterative, p_iterative] = run("fgmres");
  EXPECT_GT(u.norm(), 0.1);
  EXPECT_LT((u - u_iterative).norm(), 1e-7 * u.norm());
  EXPECT_LT((p - p_iterative).norm(), 1e-7 * p.norm());
} // ... agrees_with_direct_solver(...)


INSTANTIATE_TEST_SUITE_P(LDG, LscFgmresTest, ::testing::Values(1, 2));


int main(int argc, char** argv)
{
  testing::InitGoogleTest(&argc, argv);
  MPIHelper::instance(argc, argv);
  return RUN_ALL_TESTS();
}
