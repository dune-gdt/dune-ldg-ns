// This file is part of the dune-ldg-ns project:
//   https://github.com/dune-gdt/dune-ldg-ns
// Copyright 2026 dune-ldg-ns developers and contributors. All rights reserved.
// License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
//      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
//          with "runtime exception" (http://www.dune-project.org/license.html)
// Authors:
//   René Fritze (2026)

/**
 * Decaying Taylor--Green vortex (2D) with LDG in space and FS-theta in time, compared to the analytical solution.
 *
 * Usage: ldg_ns_taylor_green <config.ini> [-key value ...]
 * Writes the discrete and the analytical velocity and pressure as a VTK time series (open the .pvd file in ParaView)
 * and prints the L2 errors.
 */
#include "config.h"

#include <array>
#include <cmath>
#include <iostream>
#include <string>

#include <dune/common/fvector.hh>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parametertree.hh>
#include <dune/common/parametertreeparser.hh>

#include <dune/xt/common/timedlogging.hh>
#include <dune/xt/grid/gridprovider/cube.hh>
#include <dune/xt/grid/grids.hh>

#include <dune/ldg-ns/operators/ldg-navier-stokes.hh>
#include <dune/ldg-ns/testcases/taylor-green.hh>
#include <dune/ldg-ns/timestepping/fractional-step-theta.hh>
#include <dune/ldg-ns/tools/errors.hh>
#include <dune/ldg-ns/tools/vtk-time-series.hh>

using namespace Dune;
using namespace Dune::GDT::NavierStokes;

using G = YASP_2D_EQUIDISTANT_OFFSET;
using GV = typename G::LeafGridView;


int main(int argc, char** argv)
{
  try {
    MPIHelper::instance(argc, argv);
    if (argc < 2) {
      std::cerr << "usage: " << argv[0] << " <config.ini> [-key value ...]" << std::endl;
      return EXIT_FAILURE;
    }
    ParameterTree config;
    ParameterTreeParser::readINITree(argv[1], config);
    ParameterTreeParser::readOptions(argc - 1, argv + 1, config);
    XT::Common::TimedLogger().create(config.get("logging.info", 0), config.get("logging.debug", -1));
    auto logger = XT::Common::TimedLogger().get("taylor_green");

    // problem and grid
    using ProblemType = TaylorGreenProblem<GV>;
    const ProblemType problem(config.get("problem.viscosity", 0.1));
    std::array<unsigned int, 2> num_elements;
    num_elements.fill(config.get("grid.num_elements", 8u));
    const auto grid = XT::Grid::make_cube_grid<G>(ProblemType::lower_left(), ProblemType::upper_right(), num_elements);
    const auto grid_view = grid.leaf_view();

    // discretization
    LdgOptions<2> options;
    options.velocity_order = config.get("discretization.velocity_order", 2);
    options.pressure_order = config.get("discretization.pressure_order", options.velocity_order - 1);
    options.eta = config.get("discretization.eta", 4. * options.velocity_order * options.velocity_order);
    options.upwind = config.get("discretization.upwind", 1.);
    const LdgNavierStokesOperator<GV> op(grid_view, problem.boundary_info(), problem.viscosity(), options);
    logger.info() << "DoFs: velocity " << op.num_velocity_dofs() << ", pressure " << op.num_pressure_dofs()
                  << std::endl;

    // time stepping
    TimeStepperOptions stepper_options;
    stepper_options.scheme = config.get<std::string>("timestepping.scheme", "fs-theta");
    stepper_options.picard_tolerance = config.get("timestepping.picard_tolerance", 1e-8);
    stepper_options.max_picard_iterations = config.get("timestepping.max_picard_iterations", 30);
    stepper_options.linear_solver.type = config.get<std::string>("timestepping.linear_solver", "sparselu");
    // The pressure is only determined up to a constant. Both the discrete and the analytical one have zero mean.
    stepper_options.linear_solver.mean_pressure_constraint = true;
    NavierStokesTimeStepper<GV> stepper(op, problem.force_function(), problem.dirichlet_function(), stepper_options);
    const double K = config.get("timestepping.dt", 0.05);
    const double t_end = config.get("timestepping.t_end", 1.);
    const auto u_0 = ProblemType::to_grid_function(problem.initial_velocity(), "u0");
    stepper.project_and_initialize(op.l2_projection(u_0, XT::Common::Parameter("t", 0.)), 0.);

    // output
    const size_t vtk_every = config.get("output.vtk_every", 1);
    VtkTimeSeries<GV> vtk(grid_view, config.get<std::string>("output.vtk_name", problem.name()));
    const auto u = problem.exact_velocity();
    const auto p = problem.exact_pressure();
    const auto u_function = problem.exact_velocity_function();
    const auto p_function = problem.exact_pressure_function();
    const int error_order = 2 * options.velocity_order + 4;
    const auto num_steps = static_cast<size_t>(std::llround(t_end / K));
    for (size_t n = 0; n <= num_steps; ++n) {
      if (n > 0)
        stepper.step(K);
      const double t = stepper.time();
      const auto u_h = op.make_velocity_function(stepper.velocity());
      const auto p_h = op.make_pressure_function(stepper.recover_pressure());
      const auto u_error = l2_compare(
          grid_view, u_h, [&](const auto& x) { return u(x, t); }, error_order);
      const auto p_error = l2_compare(
          grid_view, p_h, [&](const auto& x) { return FieldVector<double, 1>(p(x, t)); }, error_order);
      logger.info() << "t = " << t << ": |u_h - u|/|u| = " << u_error.error / u_error.norm
                    << ", |p_h - p|/|p| = " << p_error.error / p_error.norm << std::endl;
      if (vtk_every > 0 && n % vtk_every == 0) {
        const XT::Common::Parameter param("t", t);
        vtk.add(u_h, "velocity");
        vtk.add(u_function, "velocity_exact", param);
        vtk.add(p_h, "pressure");
        vtk.add(p_function, "pressure_exact", param);
        vtk.write(t);
      }
    }
  } catch (Dune::Exception& e) {
    std::cerr << "\nDUNE reported error: " << e.what() << std::endl;
    return EXIT_FAILURE;
  } catch (std::exception& e) {
    std::cerr << "\nstl reported error: " << e.what() << std::endl;
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
} // ... main(...)
