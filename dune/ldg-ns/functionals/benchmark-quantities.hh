// This file is part of the dune-ldg-ns project:
//   https://github.com/dune-gdt/dune-ldg-ns
// Copyright 2026 dune-ldg-ns developers and contributors. All rights reserved.
// License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
//      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
//          with "runtime exception" (http://www.dune-project.org/license.html)
// Authors:
//   René Fritze (2026)

/**
 * \file  benchmark-quantities.hh
 * \brief Boundary tractions and drag/lift forces from the LDG numerical fluxes, point values of DG functions.
 */
#ifndef DUNE_LDG_NS_FUNCTIONALS_BENCHMARK_QUANTITIES_HH
#define DUNE_LDG_NS_FUNCTIONALS_BENCHMARK_QUANTITIES_HH

#include <functional>
#include <optional>
#include <vector>

#include <dune/common/fvector.hh>
#include <dune/geometry/quadraturerules.hh>
#include <dune/geometry/referenceelements.hh>

#include <dune/ldg-ns/local/integrands/ldg.hh>
#include <dune/ldg-ns/operators/ldg-navier-stokes.hh>

namespace Dune {
namespace GDT {
namespace NavierStokes {


/// \brief Traction and pressure on one boundary face, see boundary_tractions().
template <size_t d>
struct BoundaryTraction
{
  FieldVector<double, d> center;
  FieldVector<double, d> normal; //!< at the center, outer normal of the fluid domain
  double volume; //!< of the face, i.e. its length in 2D
  FieldVector<double, d> force; //!< exerted by the fluid, integrated over the face
  double pressure; //!< integrated over the face
  double flux; //!< u . n, integrated over the face
};


/**
 * \brief Force exerted by the fluid on each boundary face S selected by on_body (a predicate on face centers):
 *
 *   F = int_S (p n - nu sigma_hat n) ds,   nu sigma_hat n = nu sigma n - nu eta / h_F (u - g),
 *
 * where n is the outer normal of the fluid domain and sigma_hat the LDG flux on Dirichlet faces, i.e. the viscous and
 * pressure traction of the discrete momentum balance. The convective boundary flux -(u.n)^- (u - g) is not included; on
 * impermeable boundaries (g.n = 0) it is quadratic in the (weakly imposed) boundary error, elsewhere only linear.
 *
 * \note The force is meaningless on outflow faces, where g is not imposed. Pressure and flux are correct there, too.
 */
template <class GV>
std::vector<BoundaryTraction<GV::dimension>> boundary_tractions(
    const LdgNavierStokesOperator<GV>& op,
    const typename LdgNavierStokesOperator<GV>::DenseVectorType& velocity,
    const typename LdgNavierStokesOperator<GV>::DenseVectorType& pressure,
    const typename LdgNavierStokesOperator<GV>::VectorGridFunctionType& dirichlet,
    const double t,
    const std::function<bool(const FieldVector<double, GV::dimension>&)>& on_body = [](const auto&) { return true; })
{
  static constexpr size_t d = GV::dimension;
  const XT::Common::Parameter param("t", t);
  const auto sigma_dofs = op.velocity_gradient(velocity, dirichlet, param);
  std::vector<decltype(op.make_scalar_function(sigma_dofs[0]))> sigma;
  for (size_t ij = 0; ij < d * d; ++ij)
    sigma.emplace_back(op.make_scalar_function(sigma_dofs[ij]));
  const auto u_h = op.make_velocity_function(velocity);
  const auto p_h = op.make_pressure_function(pressure);
  auto local_u = u_h.local_function();
  auto local_p = p_h.local_function();
  auto local_g = dirichlet.local_function();
  std::vector<decltype(sigma[0].local_function())> local_sigma;
  for (size_t ij = 0; ij < d * d; ++ij)
    local_sigma.emplace_back(sigma[ij].local_function());
  const auto face_diameter = LocalIntegrands::default_face_diameter<typename LdgNavierStokesOperator<GV>::I>();
  const double nu = op.viscosity();
  const double eta = op.effective_eta();
  const int order = 2 * op.options().velocity_order + 2;
  std::vector<BoundaryTraction<d>> tractions;
  for (auto&& element : elements(op.grid_view())) {
    if (!element.hasBoundaryIntersections())
      continue;
    for (auto&& intersection : intersections(op.grid_view(), element)) {
      if (!intersection.boundary() || intersection.neighbor() || !on_body(intersection.geometry().center()))
        continue;
      local_u->bind(element);
      local_p->bind(element);
      local_g->bind(element);
      for (auto& ls : local_sigma)
        ls->bind(element);
      const double penalty = nu * eta / face_diameter(intersection);
      const auto face_geometry = intersection.geometry();
      BoundaryTraction<d> traction{
          face_geometry.center(), intersection.centerUnitOuterNormal(), face_geometry.volume(), {}, 0., 0.};
      for (auto&& qp : QuadratureRules<double, d - 1>::rule(intersection.type(), order)) {
        const auto x_face = qp.position();
        const double weight = qp.weight() * face_geometry.integrationElement(x_face);
        const auto x = intersection.geometryInInside().global(x_face);
        const auto n = intersection.unitOuterNormal(x_face);
        const auto u = local_u->evaluate(x);
        const auto g = local_g->evaluate(x, param);
        const double p = local_p->evaluate(x)[0];
        traction.pressure += weight * p;
        traction.flux += weight * (u * n);
        for (size_t ii = 0; ii < d; ++ii) {
          double sigma_n = 0.;
          for (size_t jj = 0; jj < d; ++jj)
            sigma_n += local_sigma[ii * d + jj]->evaluate(x)[0] * n[jj];
          traction.force[ii] += weight * (p * n[ii] - nu * sigma_n + penalty * (u[ii] - g[ii]));
        }
      }
      tractions.push_back(traction);
    }
  }
  return tractions;
} // ... boundary_tractions(...)


/// \brief Force exerted by the fluid on the part of the boundary selected by on_body, see boundary_tractions().
template <class GV>
FieldVector<double, GV::dimension>
body_force(const LdgNavierStokesOperator<GV>& op,
           const typename LdgNavierStokesOperator<GV>::DenseVectorType& velocity,
           const typename LdgNavierStokesOperator<GV>::DenseVectorType& pressure,
           const typename LdgNavierStokesOperator<GV>::VectorGridFunctionType& dirichlet,
           const double t,
           const std::function<bool(const FieldVector<double, GV::dimension>&)>& on_body)
{
  FieldVector<double, GV::dimension> force(0.);
  for (const auto& traction : boundary_tractions(op, velocity, pressure, dirichlet, t, on_body))
    force += traction.force;
  return force;
}


/**
 * \brief Point value of a discrete function (brute-force element search, meant for a few output points).
 * \note Returns the value of the first element containing x; for x on a face, the (discontinuous) value is taken from
 *       an arbitrary adjacent element.
 */
template <class GV, size_t r, class R>
std::optional<FieldVector<R, r>>
point_value(const GV& grid_view,
            const XT::Functions::GridFunctionInterface<XT::Grid::extract_entity_t<GV>, r, 1, R>& function,
            const FieldVector<double, GV::dimension>& x)
{
  auto local_function = function.local_function();
  for (auto&& element : elements(grid_view)) {
    const auto geometry = element.geometry();
    const auto x_local = geometry.local(x);
    if (referenceElement(geometry).checkInside(x_local)) {
      local_function->bind(element);
      FieldVector<R, r> value = local_function->evaluate(x_local);
      return value;
    }
  }
  return std::nullopt;
} // ... point_value(...)


} // namespace NavierStokes
} // namespace GDT
} // namespace Dune

#endif // DUNE_LDG_NS_FUNCTIONALS_BENCHMARK_QUANTITIES_HH
