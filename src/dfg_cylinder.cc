// This file is part of the dune-ldg-ns project:
//   https://github.com/dune-gdt/dune-ldg-ns
// Copyright 2026 dune-ldg-ns developers and contributors. All rights reserved.
// License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
//      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
//          with "runtime exception" (http://www.dune-project.org/license.html)
// Authors:
//   René Fritze (2026)

/**
 * DFG benchmarks 2D-2 / 2D-3 (flow around a cylinder) with LDG in space and FS-theta in time.
 *
 * Usage: ldg_ns_dfg_cylinder <config.ini> [-key value ...]
 * Writes one CSV line per macro time step: t, c_D, c_L, Delta p (and Picard iterations). With output.vtk_every = n > 0,
 * velocity and pressure of every n-th step are written as a VTK time series (open the .pvd file in ParaView).
 */
#include "config.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <memory>
#include <string>

#include <dune/common/parametertree.hh>
#include <dune/alugrid/grid.hh>
#include <dune/grid/io/file/gmshreader.hh>

#include <dune/xt/common/timedlogging.hh>

#include <dune/ldg-ns/functionals/benchmark-quantities.hh>
#include <dune/ldg-ns/operators/ldg-navier-stokes.hh>
#include <dune/ldg-ns/testcases/dfg-cylinder.hh>
#include <dune/ldg-ns/timestepping/fractional-step-theta.hh>
#include <dune/ldg-ns/tools/vtk-time-series.hh>

#include "example.hh"

using namespace Dune;
using namespace Dune::GDT::NavierStokes;

using G = Dune::ALUGrid<2, 2, Dune::simplex, Dune::conforming>;
using GV = typename G::LeafGridView;


void run(const ParameterTree& config)
{
  auto logger = XT::Common::TimedLogger().get("dfg_cylinder");

  // problem and grid
  using ProblemType = DfgCylinderProblem<GV>;
  const auto variant_name = config.get<std::string>("problem.variant", "2d-2");
  const ProblemType problem(variant_name == "2d-3" ? ProblemType::Variant::dfg_2d_3 : ProblemType::Variant::dfg_2d_2);
  GridFactory<G> factory;
  GmshReader<G>::read(factory, config.get<std::string>("grid.filename"), /*verbose=*/false, /*boundary=*/false);
  std::unique_ptr<G> grid(factory.createGrid());
  grid->globalRefine(config.get("grid.refinements", 0));
  const auto grid_view = grid->leafGridView();
  logger.info() << "grid: " << grid_view.size(0) << " triangles" << std::endl;

  // discretization
  const auto options = read_ldg_options<2>(config);
  const LdgNavierStokesOperator<GV> op(grid_view, problem.boundary_info(), problem.viscosity(), options);
  logger.info() << "DoFs: velocity " << op.num_velocity_dofs() << ", pressure " << op.num_pressure_dofs() << std::endl;

  // time stepping
  const auto stepper_options = read_time_stepper_options(config);
  NavierStokesTimeStepper<GV> stepper(op, problem.force_function(), problem.dirichlet_function(), stepper_options);
  const double K = config.get("timestepping.dt", 0.01);
  const double t_end = config.get("timestepping.t_end", problem.end_time());
  const auto num_steps = num_time_steps(t_end, K);
  stepper.initialize(
      op.l2_projection(ProblemType::to_grid_function(problem.initial_velocity(), "u0"), XT::Common::Parameter("t", 0.)),
      0.);
  const bool recover_pressure = config.get<std::string>("output.pressure", "recovered") == "recovered";

  // output
  std::ofstream csv(config.get<std::string>("output.csv", problem.name() + ".csv"));
  csv << "t,c_D,c_L,delta_p,picard" << std::endl;
  const auto dirichlet = problem.dirichlet_function();
  const double U_mean = 1.;
  const double coefficient = 2. / (U_mean * U_mean * ProblemType::D);
  const FieldVector<double, 2> a1{0.15, 0.2};
  const FieldVector<double, 2> a2{0.25, 0.2};
  const size_t vtk_every = config.get("output.vtk_every", 0);
  VtkTimeSeries<GV> vtk(grid_view, config.get<std::string>("output.vtk_name", problem.name()), options.velocity_order);
  for (size_t n = 1; n <= num_steps; ++n) {
    stepper.step(K);
    const double t = stepper.time();
    const auto p = recover_pressure ? stepper.recover_pressure() : stepper.pressure_multiplier();
    const auto force = body_force(
        op, stepper.velocity(), p, dirichlet, t, [](const auto& x) { return ProblemType::on_cylinder(x, 1e-3); });
    const auto p_h = op.make_pressure_function(p);
    const auto p1 = point_value(grid_view, p_h, a1);
    const auto p2 = point_value(grid_view, p_h, a2);
    const double delta_p = (p1 && p2) ? (*p1)[0] - (*p2)[0] : std::nan("");
    csv << std::setprecision(10) << t << "," << coefficient * force[0] << "," << coefficient * force[1] << ","
        << delta_p << "," << stepper.last_picard_iterations() << std::endl;
    logger.info() << "t = " << t << ": c_D = " << coefficient * force[0] << ", c_L = " << coefficient * force[1]
                  << ", dp = " << delta_p << " (" << stepper.last_picard_iterations() << " Picard its)" << std::endl;
    if (vtk_every > 0 && n % vtk_every == 0) {
      const auto u_h = op.make_velocity_function(stepper.velocity());
      vtk.add(u_h, "velocity");
      vtk.add(p_h, "pressure");
      vtk.write(t);
    }
  }
} // ... run(...)


int main(int argc, char** argv)
{
  return run_example(argc, argv, run);
}
