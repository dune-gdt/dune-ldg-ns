// This file is part of the dune-ldg-ns project:
//   https://github.com/dune-gdt/dune-ldg-ns
// Copyright 2026 dune-ldg-ns developers and contributors. All rights reserved.
// License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
//      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
//          with "runtime exception" (http://www.dune-project.org/license.html)
// Authors:
//   René Fritze (2026)

/**
 * Flow through a straight vessel: the exact solution (Poiseuille flow) is in the discrete spaces, so that velocity,
 * pressure and the tractions on the walls have to be exact.
 */
#include "config.h"

#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include <dune/common/exceptions.hh>
#include <dune/common/parallel/mpihelper.hh>

#include <dune/xt/grid/gridprovider/cube.hh>
#include <dune/xt/grid/grids.hh>

#include <dune/ldg-ns/functionals/benchmark-quantities.hh>
#include <dune/ldg-ns/operators/ldg-navier-stokes.hh>
#include <dune/ldg-ns/testcases/vessel.hh>
#include <dune/ldg-ns/timestepping/fractional-step-theta.hh>

using namespace Dune;
using namespace Dune::GDT::NavierStokes;

using G = YASP_2D_EQUIDISTANT_OFFSET;
using GV = typename G::LeafGridView;


GTEST_TEST(InflowWaveform, is_a_fourier_series)
{
  const InflowWaveform constant{2.};
  EXPECT_DOUBLE_EQ(constant(0.3), 2.);
  const InflowWaveform waveform{2., 0.8, {0.25, 0.}, {0., -0.5}};
  EXPECT_NEAR(waveform(0.), 2. * 1.25, 1e-14);
  EXPECT_NEAR(waveform(0.1), 2. * (1. + 0.25 * std::sqrt(0.5) - 0.5), 1e-14);
  EXPECT_NEAR(waveform(0.9), waveform(0.1), 1e-14);
}


GTEST_TEST(Vessel, rejects_invalid_parameters)
{
  EXPECT_THROW(VesselProblem<GV>(0., 1., 1., {}), Dune::RangeError);
  EXPECT_THROW(VesselProblem<GV>(1., 1., -1., {}), Dune::RangeError);
}


GTEST_TEST(Vessel, poiseuille_flow_is_exact)
{
  const double height = 3.;
  const double length = 6.;
  const double nu = 3.3;
  const double mean_velocity = 20.;
  const VesselProblem<GV> problem(height, length, nu, InflowWaveform{mean_velocity});
  const auto grid = XT::Grid::make_cube_grid<G>(
      FieldVector<double, 2>(0.), FieldVector<double, 2>{length, height}, std::array<unsigned int, 2>{6, 3});
  const auto grid_view = grid.leaf_view();
  const LdgNavierStokesOperator<GV> op(grid_view, problem.boundary_info(), nu);
  const auto dirichlet = problem.dirichlet_function();
  TimeStepperOptions options;
  options.max_picard_iterations = 100;
  NavierStokesTimeStepper<GV> stepper(op, problem.force_function(), dirichlet, options);
  stepper.solve_steady();
  ASSERT_TRUE(stepper.last_picard_converged());

  const double pressure_gradient = 12. * nu * mean_velocity / (height * height);
  const double wall_shear = 6. * nu * mean_velocity / height;
  const auto exact_pressure = [&](const auto& x) { return pressure_gradient * (length - x[0]); };
  const double tolerance = 1e-6 * exact_pressure(FieldVector<double, 2>(0.));

  const auto tractions = boundary_tractions(op, stepper.velocity(), stepper.pressure_multiplier(), dirichlet, 0.);
  ASSERT_EQ(tractions.size(), 18);
  FieldVector<double, 2> force_on_walls(0.);
  for (const auto& face : tractions) {
    EXPECT_NEAR(face.volume, 1., 1e-12);
    EXPECT_NEAR(face.pressure, exact_pressure(face.center) * face.volume, tolerance);
    if (problem.on_inlet(face.center)) {
      EXPECT_NEAR(face.normal[0], -1., 1e-12);
    } else if (problem.on_outlet(face.center)) {
      EXPECT_NEAR(face.normal[0], 1., 1e-12);
    } else {
      EXPECT_NEAR(face.force[0], wall_shear * face.volume, tolerance);
      EXPECT_NEAR(face.force[1], face.normal[1] * exact_pressure(face.center) * face.volume, tolerance);
      force_on_walls += face.force;
    }
  }
  EXPECT_NEAR(force_on_walls[0], 2. * wall_shear * length, 12. * tolerance);

  const auto is_wall = [&](const auto& x) { return !problem.on_inlet(x) && !problem.on_outlet(x); };
  const auto force = body_force(op, stepper.velocity(), stepper.pressure_multiplier(), dirichlet, 0., is_wall);
  EXPECT_NEAR(force[0], force_on_walls[0], 1e-10);
  EXPECT_NEAR(force[1], force_on_walls[1], 1e-10);
}


/// \brief Convergence in the last allowed Picard iteration is a success, unlike running out of iterations.
GTEST_TEST(Vessel, steady_solver_reports_convergence)
{
  const auto grid = XT::Grid::make_cube_grid<G>(
      FieldVector<double, 2>(0.), FieldVector<double, 2>{2., 1.}, std::array<unsigned int, 2>{2, 1});
  const auto grid_view = grid.leaf_view();
  TimeStepperOptions options;
  options.max_picard_iterations = 1;
  for (const double mean_velocity : {0., 1.}) {
    const VesselProblem<GV> problem(1., 2., 1., InflowWaveform{mean_velocity});
    const LdgNavierStokesOperator<GV> op(grid_view, problem.boundary_info(), problem.viscosity());
    NavierStokesTimeStepper<GV> stepper(op, problem.force_function(), problem.dirichlet_function(), options);
    EXPECT_EQ(stepper.solve_steady(), 1);
    EXPECT_EQ(stepper.last_picard_converged(), mean_velocity == 0.);
  }
}


/// \brief A step fails if one of its substeps does, not only if the last one does.
GTEST_TEST(Vessel, step_reports_convergence_of_all_substeps)
{
  const auto grid = XT::Grid::make_cube_grid<G>(
      FieldVector<double, 2>(0.), FieldVector<double, 2>{2., 1.}, std::array<unsigned int, 2>{2, 1});
  const auto grid_view = grid.leaf_view();
  const VesselProblem<GV> problem(1., 2., 1., InflowWaveform{1.});
  const LdgNavierStokesOperator<GV> op(grid_view, problem.boundary_info(), problem.viscosity());
  bool only_an_early_substep_failed = false;
  for (size_t max_iterations = 1; max_iterations <= 20; ++max_iterations) {
    TimeStepperOptions options;
    options.max_picard_iterations = max_iterations;
    using Stepper = NavierStokesTimeStepper<GV>;
    Stepper stepper(op, problem.force_function(), problem.dirichlet_function(), options);
    Stepper reference(op, problem.force_function(), problem.dirichlet_function(), options);
    bool all = true;
    bool last = true;
    for (const auto& substep : reference.substeps(0.1)) {
      reference.solve_substep(substep);
      last = reference.last_picard_converged();
      all = all && last;
    }
    stepper.step(0.1);
    EXPECT_EQ(stepper.last_picard_converged(), all) << max_iterations;
    only_an_early_substep_failed |= last && !all;
  }
  EXPECT_TRUE(only_an_early_substep_failed);
}


int main(int argc, char** argv)
{
  testing::InitGoogleTest(&argc, argv);
  MPIHelper::instance(argc, argv);
  return RUN_ALL_TESTS();
}
