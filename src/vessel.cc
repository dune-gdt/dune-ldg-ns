// This file is part of the dune-ldg-ns project:
//   https://github.com/dune-gdt/dune-ldg-ns
// Copyright 2026 dune-ldg-ns developers and contributors. All rights reserved.
// License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
//      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
//          with "runtime exception" (http://www.dune-project.org/license.html)
// Authors:
//   René Fritze (2026)

/**
 * Flow through a planar vessel of arbitrary shape (e.g. a stenosed or stented artery) with LDG in space and FS-theta in
 * time, see notebooks/stented_artery.ipynb.
 *
 * Usage: ldg_ns_vessel <config.ini> [-key value ...]
 *
 * Starts from the steady flow for the inflow at t = 0. With timestepping.t_end = 0, that is the result.
 * Writes, for t = 0 and after every time step,
 *  - <output.name>.csv: t, mean inflow velocity, mean pressure at inlet and outlet, Picard iterations,
 *  - <output.name>_wall.csv: center, outer normal, length and mean traction (force on the wall per length) of each wall
 *    face,
 * and, for t = 0 and every output.vtk_every-th step, velocity and pressure to the VTK time series <output.name>.pvd.
 * Pressure and traction are kinematic, i.e. divided by the density.
 */
#include "config.h"

#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <dune/common/exceptions.hh>
#include <dune/common/parametertree.hh>
#include <dune/alugrid/grid.hh>
#include <dune/grid/io/file/gmshreader.hh>

#include <dune/xt/common/timedlogging.hh>

#include <dune/ldg-ns/functionals/benchmark-quantities.hh>
#include <dune/ldg-ns/operators/ldg-navier-stokes.hh>
#include <dune/ldg-ns/testcases/vessel.hh>
#include <dune/ldg-ns/timestepping/fractional-step-theta.hh>
#include <dune/ldg-ns/tools/vtk-time-series.hh>

#include "example.hh"

using namespace Dune;
using namespace Dune::GDT::NavierStokes;

using G = Dune::ALUGrid<2, 2, Dune::simplex, Dune::conforming>;
using GV = typename G::LeafGridView;


void run(const ParameterTree& config)
{
  auto logger = XT::Common::TimedLogger().get("vessel");

  // problem and grid
  InflowWaveform waveform;
  waveform.mean = config.get<double>("problem.mean_velocity");
  waveform.period = config.get("problem.period", 1.);
  waveform.cosine = config.get("problem.waveform_cosine", std::vector<double>());
  waveform.sine = config.get("problem.waveform_sine", std::vector<double>());
  const VesselProblem<GV> problem(config.get<double>("problem.height"),
                                  config.get<double>("problem.length"),
                                  config.get<double>("problem.viscosity"),
                                  waveform);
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

  // output
  const auto dirichlet = problem.dirichlet_function();
  const std::filesystem::path name(config.get<std::string>("output.name", problem.name()));
  if (name.has_parent_path())
    std::filesystem::create_directories(name.parent_path());
  auto csv = open_csv(name.string() + ".csv");
  csv << "t,mean_inflow_velocity,inlet_pressure,outlet_pressure,picard" << std::endl;
  auto wall_csv = open_csv(name.string() + "_wall.csv");
  wall_csv << "t,x,y,normal_x,normal_y,length,traction_x,traction_y" << std::endl;
  VtkTimeSeries<GV> vtk(grid_view, name, options.velocity_order);
  const auto write = [&](const auto& stepper, const auto& pressure, const bool write_vtk) {
    const double t = stepper.time();
    double inlet_pressure = 0.;
    double inlet_length = 0.;
    double outlet_pressure = 0.;
    double outlet_length = 0.;
    for (const auto& face : boundary_tractions(op, stepper.velocity(), pressure, dirichlet, t)) {
      if (problem.on_inlet(face.center)) {
        inlet_pressure += face.pressure;
        inlet_length += face.volume;
      } else if (problem.on_outlet(face.center)) {
        outlet_pressure += face.pressure;
        outlet_length += face.volume;
      } else {
        wall_csv << t << "," << face.center[0] << "," << face.center[1] << "," << face.normal[0] << ","
                 << face.normal[1] << "," << face.volume << "," << face.force[0] / face.volume << ","
                 << face.force[1] / face.volume << "\n";
      }
    }
    DUNE_THROW_IF(!(inlet_length > 0. && outlet_length > 0.),
                  Dune::GridError,
                  "The grid has no faces at x = 0 or x = problem.length!");
    csv << t << "," << problem.mean_inflow_velocity(t) << "," << inlet_pressure / inlet_length << ","
        << outlet_pressure / outlet_length << "," << stepper.last_picard_iterations() << std::endl;
    logger.info() << "t = " << t << ": inlet pressure " << inlet_pressure / inlet_length << " ("
                  << stepper.last_picard_iterations() << " Picard its)" << std::endl;
    if (write_vtk) {
      const auto u_h = op.make_velocity_function(stepper.velocity());
      const auto p_h = op.make_pressure_function(pressure);
      vtk.add(u_h, "velocity");
      vtk.add(p_h, "pressure");
      vtk.write(t);
    }
  };

  // steady flow
  const auto stepper_options = read_time_stepper_options(config);
  NavierStokesTimeStepper<GV> stepper(op, problem.force_function(), dirichlet, stepper_options);
  stepper.solve_steady(0.);
  DUNE_THROW_IF(!stepper.last_picard_converged(),
                Dune::MathError,
                "The steady Picard iteration did not converge in " << stepper_options.max_picard_iterations
                                                                   << " iterations!");
  const int vtk_every = config.get("output.vtk_every", 1);
  DUNE_THROW_IF(vtk_every < 0, Dune::RangeError, "output.vtk_every must not be negative!");
  write(stepper, stepper.pressure_multiplier(), vtk_every > 0);

  // time stepping
  const double t_end = config.get("timestepping.t_end", 0.);
  const double dt = config.get("timestepping.dt", 0.01);
  const size_t num_steps = t_end > 0. ? num_time_steps(t_end, dt) : 0;
  const bool stabilized = options.pressure_penalty > 0.; // there is no pressure recovery then
  for (size_t n = 1; n <= num_steps; ++n) {
    checked_step(stepper, dt);
    write(stepper,
          stabilized ? stepper.pressure_multiplier() : stepper.recover_pressure(),
          vtk_every > 0 && n % vtk_every == 0);
  }
  // the destructors would ignore errors
  csv.close();
  wall_csv.close();
} // ... run(...)


int main(int argc, char** argv)
{
  return run_example(argc, argv, run);
}
