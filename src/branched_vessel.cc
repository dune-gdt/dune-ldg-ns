// This file is part of the dune-ldg-ns project:
//   https://github.com/dune-gdt/dune-ldg-ns
// Copyright 2026 dune-ldg-ns developers and contributors. All rights reserved.
// License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
//      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
//          with "runtime exception" (http://www.dune-project.org/license.html)
// Authors:
//   René Fritze (2026)

/**
 * Pulsatile flow through a branched 3D vessel (e.g. the aortic arch) with LDG in space and a theta scheme in time, see
 * notebooks/aortic_arch.ipynb.
 *
 * Usage: ldg_ns_branched_vessel <config.ini> [-key value ...]
 *
 * Starts at rest. Writes, after every output.every-th time step,
 *  - <output.name>.csv: t, flow rate, outward flux and mean pressure of each opening, Picard and linear iterations,
 *  - <output.name>_wall.csv: center, outer normal, area and mean traction (force on the wall per area) of each wall
 * face,
 *  - velocity and pressure to the VTK time series <output.name>.pvd.
 * Pressure and traction are kinematic, i.e. divided by the density. The pressure is the multiplier of the time stepping
 * scheme, which is only accurate to first order in time. (Its recovery needs an LU factorization, too expensive in 3D.)
 */
#include "config.h"

#include <filesystem>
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
#include <dune/ldg-ns/testcases/branched-vessel.hh>
#include <dune/ldg-ns/timestepping/fractional-step-theta.hh>
#include <dune/ldg-ns/tools/vtk-time-series.hh>

#include "example.hh"

using namespace Dune;
using namespace Dune::GDT::NavierStokes;

using G = Dune::ALUGrid<3, 3, Dune::simplex, Dune::conforming>;
using GV = typename G::LeafGridView;


static std::vector<VesselOpening> read_openings(const ParameterTree& config)
{
  std::vector<VesselOpening> openings;
  for (const auto& name : config.getSubKeys()) {
    const auto& sub = config.sub(name);
    VesselOpening opening{name,
                          sub.get<FieldVector<double, 3>>("center"),
                          sub.get<FieldVector<double, 3>>("normal"),
                          sub.get<double>("radius")};
    if (sub.hasKey("share"))
      opening.share = sub.get<double>("share");
    openings.push_back(opening);
  }
  return openings;
}


void run(const ParameterTree& config)
{
  auto logger = XT::Common::TimedLogger().get("branched_vessel");

  // problem and grid
  InflowWaveform flow_rate;
  flow_rate.mean = config.get<double>("problem.mean_flow_rate");
  flow_rate.period = config.get("problem.period", 1.);
  flow_rate.cosine = config.get("problem.waveform_cosine", std::vector<double>());
  flow_rate.sine = config.get("problem.waveform_sine", std::vector<double>());
  const BranchedVesselProblem<GV> problem(read_openings(config.sub("openings")),
                                          config.get<double>("problem.viscosity"),
                                          flow_rate,
                                          config.get("problem.profile_exponent", 2.));
  GridFactory<G> factory;
  GmshReader<G>::read(factory, config.get<std::string>("grid.filename"), /*verbose=*/false, /*boundary=*/false);
  const std::unique_ptr<G> grid(factory.createGrid());
  const auto grid_view = grid->leafGridView();
  logger.info() << "grid: " << grid_view.size(0) << " tetrahedra" << std::endl;

  // discretization
  const auto options = read_ldg_options<3>(config);
  const LdgNavierStokesOperator<GV> op(grid_view, problem.boundary_info(), problem.viscosity(), options);
  logger.info() << "DoFs: velocity " << op.num_velocity_dofs() << ", pressure " << op.num_pressure_dofs() << std::endl;

  // output
  const auto dirichlet = problem.dirichlet_function();
  const auto& openings = problem.openings();
  const std::filesystem::path name(config.get<std::string>("output.name", problem.name()));
  if (name.has_parent_path())
    std::filesystem::create_directories(name.parent_path());
  auto csv = open_csv(name.string() + ".csv");
  csv << "t,flow_rate";
  for (const auto& opening : openings)
    csv << "," << opening.name << "_flux," << opening.name << "_pressure";
  csv << ",picard,linear" << std::endl;
  auto wall_csv = open_csv(name.string() + "_wall.csv");
  wall_csv << "t,x,y,z,normal_x,normal_y,normal_z,area,traction_x,traction_y,traction_z" << std::endl;
  VtkTimeSeries<GV> vtk(grid_view, name, options.velocity_order);

  // time stepping
  NavierStokesTimeStepper<GV> stepper(op, problem.force_function(), dirichlet, read_time_stepper_options(config));
  const double dt = config.get<double>("timestepping.dt");
  const size_t num_steps = num_time_steps(config.get<double>("timestepping.t_end"), dt);
  const int every = config.get("output.every", 1);
  DUNE_THROW_IF(every <= 0 || static_cast<size_t>(every) > num_steps,
                Dune::RangeError,
                "output.every has to be between 1 and the number of time steps, " << num_steps << "!");
  for (size_t n = 1; n <= num_steps; ++n) {
    checked_step(stepper, dt);
    const double t = stepper.time();
    logger.info() << "t = " << t << ": " << stepper.last_picard_iterations() << " Picard its, "
                  << stepper.last_linear_iterations() << " linear its" << std::endl;
    if (n % every != 0)
      continue;
    const auto& pressure = stepper.pressure_multiplier();
    std::vector<double> area(openings.size(), 0.);
    std::vector<double> flux(openings.size(), 0.);
    std::vector<double> integrated_pressure(openings.size(), 0.);
    for (const auto& face : boundary_tractions(op, stepper.velocity(), pressure, dirichlet, t)) {
      if (const auto index = problem.opening(face.center)) {
        area[*index] += face.volume;
        flux[*index] += face.flux;
        integrated_pressure[*index] += face.pressure;
      } else {
        wall_csv << t;
        for (const auto& vector : {face.center, face.normal})
          for (const auto& value : vector)
            wall_csv << "," << value;
        wall_csv << "," << face.volume;
        for (const auto& value : face.force)
          wall_csv << "," << value / face.volume;
        wall_csv << "\n";
      }
    }
    csv << t << "," << problem.flow_rate(t);
    for (size_t ii = 0; ii < openings.size(); ++ii) {
      DUNE_THROW_IF(
          !(area[ii] > 0.), Dune::GridError, "The grid has no faces at the opening '" << openings[ii].name << "'!");
      csv << "," << flux[ii] << "," << integrated_pressure[ii] / area[ii];
    }
    csv << "," << stepper.last_picard_iterations() << "," << stepper.last_linear_iterations() << std::endl;
    const auto u_h = op.make_velocity_function(stepper.velocity());
    const auto p_h = op.make_pressure_function(pressure);
    vtk.add(u_h, "velocity");
    vtk.add(p_h, "pressure");
    vtk.write(t);
  }
  // the destructors would ignore errors
  csv.close();
  wall_csv.close();
} // ... run(...)


int main(int argc, char** argv)
{
  return run_example(argc, argv, run);
}
