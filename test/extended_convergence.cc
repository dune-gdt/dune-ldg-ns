// This file is part of the dune-ldg-ns project:
//   https://github.com/dune-gdt/dune-ldg-ns
// Copyright 2026 dune-ldg-ns developers and contributors. All rights reserved.
// License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
//      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
//          with "runtime exception" (http://www.dune-project.org/license.html)
// Authors:
//   René Fritze (2026)

/**
 * Extended grid convergence studies, complementing kovasznay.cc (steady, 2D, uniform rectangles):
 *   - Kovasznay flow on distorted triangles,
 *   - a manufactured solution with do-nothing outflow on distorted triangles, including the force on a wall,
 *   - steady Ethier--Steinman flow (fully 3D) on cubes,
 *   - unsteady Taylor--Green vortex, with a fixed time step and with K ~ h.
 *
 * All errors are measured against exact solutions. These tests are labeled "dune-ldg-ns-extended" and only run on
 * demand, see README.md ("Extended tests").
 */
#include "config.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <dune/common/parallel/mpihelper.hh>
#include <dune/geometry/type.hh>
#include <dune/grid/common/gridfactory.hh>

#include <dune/xt/common/timedlogging.hh>
#include <dune/xt/grid/gridprovider/cube.hh>
#include <dune/xt/grid/grids.hh>

#include <dune/ldg-ns/functionals/benchmark-quantities.hh>
#include <dune/ldg-ns/operators/ldg-navier-stokes.hh>
#include <dune/ldg-ns/testcases/ethier-steinman.hh>
#include <dune/ldg-ns/testcases/kovasznay.hh>
#include <dune/ldg-ns/testcases/manufactured-outflow.hh>
#include <dune/ldg-ns/testcases/taylor-green.hh>
#include <dune/ldg-ns/timestepping/fractional-step-theta.hh>
#include <dune/ldg-ns/tools/errors.hh>

using namespace Dune;
using namespace Dune::GDT;
using namespace Dune::GDT::NavierStokes;

using TriangleGrid = ALU_2D_SIMPLEX_CONFORMING;


/// \brief Collects one line of errors per refinement level, prints them and checks the EOC of the last two levels.
/// \note  Only ratios of h matter, for the distorted triangles it is relative to the coarse grid.
class ConvergenceTable
{
public:
  ConvergenceTable(std::string title, std::vector<std::string> quantities)
    : title_(std::move(title))
    , quantities_(std::move(quantities))
  {
  }

  void add(const double h, const std::vector<double>& errors)
  {
    ASSERT_EQ(errors.size(), quantities_.size());
    h_.push_back(h);
    errors_.push_back(errors);
  }

  double eoc(const size_t level, const size_t quantity) const
  {
    return std::log(errors_[level - 1][quantity] / errors_[level][quantity]) / std::log(h_[level - 1] / h_[level]);
  }

  void check(const std::vector<double>& expected_min_eoc) const
  {
    ASSERT_EQ(expected_min_eoc.size(), quantities_.size());
    ASSERT_GE(h_.size(), 2u);
    std::cout << "\n" << title_ << "\n" << std::setw(10) << "h";
    for (const auto& quantity : quantities_)
      std::cout << std::setw(14) << quantity << std::setw(8) << "EOC";
    std::cout << std::endl;
    for (size_t ll = 0; ll < h_.size(); ++ll) {
      std::cout << std::defaultfloat << std::setprecision(4) << std::setw(10) << h_[ll];
      for (size_t qq = 0; qq < quantities_.size(); ++qq) {
        std::cout << std::scientific << std::setprecision(3) << std::setw(14) << errors_[ll][qq] << std::fixed
                  << std::setprecision(2) << std::setw(8);
        if (ll > 0)
          std::cout << eoc(ll, qq);
        else
          std::cout << "-";
      }
      std::cout << std::endl;
    }
    std::cout << std::defaultfloat;
    for (size_t qq = 0; qq < quantities_.size(); ++qq)
      EXPECT_GT(eoc(h_.size() - 1, qq), expected_min_eoc[qq]) << title_ << ", " << quantities_[qq];
  } // ... check(...)

private:
  const std::string title_;
  const std::vector<std::string> quantities_;
  std::vector<double> h_;
  std::vector<std::vector<double>> errors_;
}; // class ConvergenceTable


template <class GV>
LdgOptions<GV::dimension> make_ldg_options(const int k)
{
  LdgOptions<GV::dimension> options;
  options.velocity_order = k;
  options.pressure_order = k - 1;
  options.eta = 4. * k * k;
  return options;
}


TimeStepperOptions make_stepper_options(const bool pure_dirichlet)
{
  TimeStepperOptions options;
  options.linear_solver.mean_pressure_constraint = pure_dirichlet;
#if HAVE_SUITESPARSE_UMFPACK
  options.linear_solver.type = "umfpack";
#endif
  options.picard_tolerance = 1e-10;
  options.max_picard_iterations = 50;
  return options;
}


/**
 * \brief Uniform refinement of a distorted coarse triangulation of a rectangle.
 *
 * The coarse grid has M x M rectangles with displaced inner vertices, cut into two triangles each. Every coarse
 * triangle is split into refinement^2 similar ones, so the grids are nested and equally distorted on all levels.
 */
std::unique_ptr<TriangleGrid> make_distorted_triangle_grid(const FieldVector<double, 2>& lower_left,
                                                           const FieldVector<double, 2>& upper_right,
                                                           const unsigned int refinement)
{
  constexpr unsigned int M = 3;
  const auto coarse_vertex = [&](const unsigned int ii, const unsigned int jj) {
    FieldVector<double, 2> x{static_cast<double>(ii), static_cast<double>(jj)};
    if (ii > 0 && ii < M)
      x[0] += 0.2 * std::sin(5. * ii + 3. * jj);
    if (jj > 0 && jj < M)
      x[1] += 0.2 * std::cos(4. * ii + 7. * jj);
    for (size_t dd = 0; dd < 2; ++dd)
      x[dd] = lower_left[dd] + x[dd] / M * (upper_right[dd] - lower_left[dd]);
    return x;
  };
  GridFactory<TriangleGrid> factory;
  const unsigned int n = M * refinement;
  for (unsigned int jj = 0; jj <= n; ++jj)
    for (unsigned int ii = 0; ii <= n; ++ii) {
      // affine interpolation on the coarse triangle that contains the vertex, the diagonal is (0, 0) -- (1, 1)
      const unsigned int ci = std::min(ii / refinement, M - 1);
      const unsigned int cj = std::min(jj / refinement, M - 1);
      const double s = static_cast<double>(ii) / refinement - ci;
      const double t = static_cast<double>(jj) / refinement - cj;
      auto x = coarse_vertex(ci, cj);
      x *= 1. - std::max(s, t);
      x.axpy(std::min(s, t), coarse_vertex(ci + 1, cj + 1));
      x.axpy(std::abs(s - t), s > t ? coarse_vertex(ci + 1, cj) : coarse_vertex(ci, cj + 1));
      factory.insertVertex(x);
    }
  for (unsigned int jj = 0; jj < n; ++jj)
    for (unsigned int ii = 0; ii < n; ++ii) {
      const unsigned int v = jj * (n + 1) + ii;
      factory.insertElement(GeometryTypes::triangle, {v, v + 1, v + n + 2});
      factory.insertElement(GeometryTypes::triangle, {v, v + n + 2, v + n + 1});
    }
  return factory.createGrid();
} // ... make_distorted_triangle_grid(...)


/// \brief Solves a steady problem, returns the errors {|u-u_h|/|u|, |p-p_h|} and those computed by additional_errors.
template <class GV, class AdditionalErrors>
std::vector<double> steady_errors(const GV& grid_view,
                                  const ProblemInterface<GV>& problem,
                                  const int k,
                                  const AdditionalErrors& additional_errors)
{
  const LdgNavierStokesOperator<GV> op(
      grid_view, problem.boundary_info(), problem.viscosity(), make_ldg_options<GV>(k));
  const auto options = make_stepper_options(problem.pure_dirichlet());
  NavierStokesTimeStepper<GV> stepper(op, problem.force_function(), problem.dirichlet_function(), options);
  EXPECT_LT(stepper.solve_steady(0.), options.max_picard_iterations);
  const auto exact_u = problem.exact_velocity();
  const auto exact_p = problem.exact_pressure();
  const auto e_u = l2_compare(
      grid_view,
      op.make_velocity_function(stepper.velocity()),
      [&](const auto& x) { return exact_u(x, 0.); },
      2 * k + 4);
  const auto e_p = l2_compare(
      grid_view,
      op.make_pressure_function(stepper.pressure_multiplier()),
      [&](const auto& x) { return FieldVector<double, 1>(exact_p(x, 0.)); },
      2 * k + 4);
  std::vector<double> errors{e_u.error / e_u.norm, problem.pure_dirichlet() ? e_p.error_up_to_constant() : e_p.error};
  for (const double error : additional_errors(op, stepper))
    errors.push_back(error);
  return errors;
} // ... steady_errors(...)


template <class GV>
std::vector<double> steady_errors(const GV& grid_view, const ProblemInterface<GV>& problem, const int k)
{
  return steady_errors(
      grid_view, problem, k, [](const auto& /*op*/, const auto& /*stepper*/) { return std::vector<double>(); });
}


/// \brief FS-theta for the 2D Taylor--Green vortex on n x n squares, errors of u and of the recovered p at time T.
std::vector<double> taylor_green_errors(const int k, const unsigned int n, const double K, const double T)
{
  using G = YASP_2D_EQUIDISTANT_OFFSET;
  using GV = typename G::LeafGridView;
  using ProblemType = TaylorGreenProblem<GV>;
  const ProblemType problem(0.1);
  auto grid = XT::Grid::make_cube_grid<G>(
      ProblemType::lower_left(), ProblemType::upper_right(), std::array<unsigned int, 2>{n, n});
  const auto grid_view = grid.leaf_view();
  const LdgNavierStokesOperator<GV> op(
      grid_view, problem.boundary_info(), problem.viscosity(), make_ldg_options<GV>(k));
  const auto options = make_stepper_options(problem.pure_dirichlet());
  NavierStokesTimeStepper<GV> stepper(op, problem.force_function(), problem.dirichlet_function(), options);
  const auto u0 = ProblemType::to_grid_function(problem.initial_velocity(), "u0");
  stepper.project_and_initialize(op.l2_projection(u0, XT::Common::Parameter("t", 0.)), 0.);
  const auto num_steps = static_cast<size_t>(std::llround(T / K));
  for (size_t nn = 0; nn < num_steps; ++nn) {
    stepper.step(K);
    EXPECT_LT(stepper.last_picard_iterations(), options.max_picard_iterations);
  }
  const auto exact_u = problem.exact_velocity();
  const auto exact_p = problem.exact_pressure();
  const auto e_u = l2_compare(
      grid_view,
      op.make_velocity_function(stepper.velocity()),
      [&](const auto& x) { return exact_u(x, T); },
      2 * k + 4);
  const auto e_p = l2_compare(
      grid_view,
      op.make_pressure_function(stepper.recover_pressure()),
      [&](const auto& x) { return FieldVector<double, 1>(exact_p(x, T)); },
      2 * k + 4);
  return {e_u.error / e_u.norm, e_p.error_up_to_constant()};
} // ... taylor_green_errors(...)


std::string pair_name(const std::string& family, const int k)
{
  return family + std::to_string(k) + "/" + family + std::to_string(k - 1);
}


/// The parameter is the velocity order k. Expected in L2: k + 1 for the velocity, k for the pressure.
class ExtendedConvergence : public ::testing::TestWithParam<int>
{};


TEST_P(ExtendedConvergence, kovasznay_triangles)
{
  using GV = typename TriangleGrid::LeafGridView;
  using ProblemType = KovasznayProblem<GV>;
  const int k = GetParam();
  const ProblemType problem(40.);
  ConvergenceTable table("Kovasznay (Re = 40), distorted triangles, " + pair_name("P", k), {"|u-u_h|/|u|", "|p-p_h|"});
  for (const unsigned int refinement : {2u, 4u, 8u}) {
    const auto grid = make_distorted_triangle_grid(ProblemType::lower_left(), ProblemType::upper_right(), refinement);
    table.add(1. / refinement, steady_errors<GV>(grid->leafGridView(), problem, k));
  }
  table.check({k + 1 - 0.3, k - 0.3});
}


TEST_P(ExtendedConvergence, outflow_triangles)
{
  using GV = typename TriangleGrid::LeafGridView;
  using ProblemType = ManufacturedOutflowProblem<GV>;
  const int k = GetParam();
  const ProblemType problem;
  ConvergenceTable table("Manufactured outflow, distorted triangles, " + pair_name("P", k),
                         {"|u-u_h|/|u|", "|p-p_h|", "|F_x-F_x,h|", "|F_y-F_y,h|"});
  const auto force_error = [&](const auto& op, const auto& stepper) {
    auto error = body_force(
        op, stepper.velocity(), stepper.pressure_multiplier(), problem.dirichlet_function(), 0., [](const auto& x) {
          return ProblemType::on_wall(x);
        });
    error -= problem.exact_wall_force();
    return std::vector<double>{std::abs(error[0]), std::abs(error[1])};
  };
  for (const unsigned int refinement : {2u, 4u, 8u}) {
    const auto grid = make_distorted_triangle_grid(ProblemType::lower_left(), ProblemType::upper_right(), refinement);
    table.add(1. / refinement, steady_errors<GV>(grid->leafGridView(), problem, k, force_error));
  }
  // no theory is claimed for the force, k + 1 is the observed order
  table.check({k + 1 - 0.3, k - 0.3, k + 1 - 0.3, k + 1 - 0.3});
}


TEST_P(ExtendedConvergence, ethier_steinman_3d)
{
  using G = YASP_3D_EQUIDISTANT_OFFSET;
  using GV = typename G::LeafGridView;
  using ProblemType = SteadyEthierSteinmanProblem<GV>;
  const int k = GetParam();
  const ProblemType problem;
  ConvergenceTable table("Steady Ethier--Steinman (3D), cubes, " + pair_name("Q", k), {"|u-u_h|/|u|", "|p-p_h|"});
  // the direct solver limits the grid size in 3D
  for (const unsigned int n : k == 1 ? std::vector<unsigned int>{2, 4, 8} : std::vector<unsigned int>{2, 3, 4}) {
    auto grid = XT::Grid::make_cube_grid<G>(
        ProblemType::lower_left(), ProblemType::upper_right(), std::array<unsigned int, 3>{n, n, n});
    table.add(2. / n, steady_errors<GV>(grid.leaf_view(), problem, k));
  }
  table.check({k + 1 - 0.3, k - 0.3});
}


TEST_P(ExtendedConvergence, taylor_green_fixed_time_step)
{
  // K is small enough for the spatial error to dominate
  const int k = GetParam();
  ConvergenceTable table("Taylor--Green 2D (nu = 0.1), squares, FS-theta, T = 0.2, K = 0.02, " + pair_name("Q", k),
                         {"|u-u_h|/|u|", "|p-p_h|"});
  for (const unsigned int n : {4u, 8u, 16u})
    table.add(2. / n, taylor_green_errors(k, n, 0.02, 0.2));
  table.check({k + 1 - 0.3, k - 0.3});
}


TEST_P(ExtendedConvergence, taylor_green_coupled_time_step)
{
  // K ~ h: the second order scheme limits the expected order of the velocity to 2
  const int k = GetParam();
  ConvergenceTable table("Taylor--Green 2D (nu = 0.1), squares, FS-theta, T = 0.8, K = 0.4 h, " + pair_name("Q", k),
                         {"|u-u_h|/|u|", "|p-p_h|"});
  for (const unsigned int n : {4u, 8u, 16u})
    table.add(2. / n, taylor_green_errors(k, n, 0.8 / n, 0.8));
  table.check({2 - 0.3, k - 0.3});
}


INSTANTIATE_TEST_SUITE_P(LDG, ExtendedConvergence, ::testing::Values(1, 2));


int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  XT::Common::TimedLogger().create(/*max_info_level=*/-1, /*max_debug_level=*/-1);
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
