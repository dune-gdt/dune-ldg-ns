// This file is part of the dune-ldg-ns project:
//   https://github.com/dune-gdt/dune-ldg-ns
// Copyright 2026 dune-ldg-ns developers and contributors. All rights reserved.
// License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
//      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
//          with "runtime exception" (http://www.dune-project.org/license.html)
// Authors:
//   René Fritze (2026)

/**
 * \file  example.hh
 * \brief What the examples have in common: startup, error handling and the options read from the config file.
 */
#ifndef DUNE_LDG_NS_SRC_EXAMPLE_HH
#define DUNE_LDG_NS_SRC_EXAMPLE_HH

#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

#include <dune/common/exceptions.hh>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parametertree.hh>
#include <dune/common/parametertreeparser.hh>

#include <dune/xt/common/timedlogging.hh>

#include <dune/ldg-ns/operators/ldg-navier-stokes.hh>
#include <dune/ldg-ns/timestepping/fractional-step-theta.hh>

namespace Dune {
namespace GDT {
namespace NavierStokes {


/// \brief Reads <config.ini> [-key value ...] from the command line and calls run(config), returns the exit code.
template <class Run>
int run_example(int argc, char** argv, const Run& run)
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
    run(config);
  } catch (Dune::Exception& e) {
    std::cerr << "\nDUNE reported error: " << e.what() << std::endl;
    return EXIT_FAILURE;
  } catch (std::exception& e) {
    std::cerr << "\nstl reported error: " << e.what() << std::endl;
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
} // ... run_example(...)


/// \brief Opens a file for writing, errors throw.
inline std::ofstream open_csv(const std::string& filename)
{
  std::ofstream file;
  file.exceptions(std::ios_base::badbit | std::ios_base::failbit);
  file.open(filename);
  file << std::setprecision(10);
  return file;
}


/// \brief The [discretization] section.
template <size_t d>
LdgOptions<d> read_ldg_options(const ParameterTree& config)
{
  LdgOptions<d> options;
  options.velocity_order = config.get("discretization.velocity_order", 2);
  options.pressure_order = config.get("discretization.pressure_order", options.velocity_order - 1);
  options.eta = config.get("discretization.eta", 4. * options.velocity_order * options.velocity_order);
  options.upwind = config.get("discretization.upwind", 1.);
  options.pressure_penalty = config.get("discretization.pressure_penalty", 0.);
  options.use_tbb = config.get("discretization.use_tbb", false);
  return options;
}


/// \brief The [timestepping] section, except for dt and t_end.
inline TimeStepperOptions read_time_stepper_options(const ParameterTree& config)
{
  TimeStepperOptions options;
  options.scheme = config.get<std::string>("timestepping.scheme", "fs-theta");
  options.picard_tolerance = config.get("timestepping.picard_tolerance", 1e-8);
  options.max_picard_iterations = config.get("timestepping.max_picard_iterations", 30);
  options.linear_solver.type = config.get<std::string>("timestepping.linear_solver", "sparselu");
  options.linear_solver.tolerance = config.get("timestepping.linear_tolerance", 1e-8);
  return options;
}


/// \brief A step of size dt, throws if the Picard iteration does not converge.
template <class TimeStepper>
void checked_step(TimeStepper& stepper, const double dt)
{
  stepper.step(dt);
  DUNE_THROW_IF(!stepper.last_picard_converged(),
                Dune::MathError,
                "The Picard iteration did not converge in the step to t = " << stepper.time() << "!");
}


/// \brief Number of time steps of size dt to reach t_end, throws if t_end is not a multiple of dt.
inline size_t num_time_steps(const double t_end, const double dt)
{
  DUNE_THROW_IF(
      !(dt > 0.) || !(t_end >= 0.), Dune::RangeError, "invalid dt = " << dt << " or t_end = " << t_end << "!");
  const double num_steps = std::round(t_end / dt);
  DUNE_THROW_IF(std::abs(num_steps * dt - t_end) > 1e-6 * t_end,
                Dune::RangeError,
                "t_end = " << t_end << " is not a multiple of dt = " << dt << "!");
  return static_cast<size_t>(num_steps);
}


} // namespace NavierStokes
} // namespace GDT
} // namespace Dune

#endif // DUNE_LDG_NS_SRC_EXAMPLE_HH
