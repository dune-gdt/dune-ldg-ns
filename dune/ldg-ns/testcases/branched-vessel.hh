// This file is part of the dune-ldg-ns project:
//   https://github.com/dune-gdt/dune-ldg-ns
// Copyright 2026 dune-ldg-ns developers and contributors. All rights reserved.
// License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
//      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
//          with "runtime exception" (http://www.dune-project.org/license.html)
// Authors:
//   René Fritze (2026)

#ifndef DUNE_LDG_NS_TESTCASES_BRANCHED_VESSEL_HH
#define DUNE_LDG_NS_TESTCASES_BRANCHED_VESSEL_HH

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <dune/common/exceptions.hh>

#include "interface.hh"
#include "vessel.hh"

namespace Dune::GDT::NavierStokes {


/// \brief A planar circular opening of a vessel.
struct VesselOpening
{
  std::string name;
  FieldVector<double, 3> center;
  FieldVector<double, 3> normal; //!< outer unit normal
  double radius;
  /// Part of the flow rate that leaves here (-1 for the inlet), prescribed. Nothing: do-nothing outflow.
  std::optional<double> share = std::nullopt;
}; // struct VesselOpening


/**
 * \brief A 3D blood vessel with rigid walls and circular openings, e.g. the aortic arch and its branches.
 *
 * The flow rate Q(t) is distributed to the openings with a prescribed share. The velocity there is normal to the
 * opening with the profile (n + 2) / n (1 - (r / R)^n) times the mean velocity: n = 2 is the parabolic Poiseuille
 * profile, larger n give blunter profiles, as in the ascending aorta. At least one opening has to be a do-nothing
 * outflow. All other boundary faces are no-slip walls. The mesh defines the shape, see notebooks/aortic_arch.ipynb.
 */
template <class GV>
class BranchedVesselProblem : public ProblemInterface<GV>
{
  using BaseType = ProblemInterface<GV>;

public:
  using BaseType::d;
  using typename BaseType::BoundaryInfoType;
  using typename BaseType::DomainType;
  using typename BaseType::VectorLambdaType;
  using typename BaseType::VelocityValueType;

  static_assert(d == 3, "This is a 3D problem!");

  /// \param flow_rate Q(t), volume per time
  BranchedVesselProblem(std::vector<VesselOpening> openings,
                        const double viscosity,
                        InflowWaveform flow_rate,
                        const double profile_exponent = 2.,
                        const double geometry_tolerance = 1e-6)
    : openings_(normalized(std::move(openings)))
    , nu_(viscosity)
    , flow_rate_(std::move(flow_rate))
    , exponent_(profile_exponent)
    , tol_(geometry_tolerance)
    , boundary_info_([openings = openings_, tol = tol_](const auto& x) {
      const auto index = find_opening(openings, x, tol);
      return index && !openings[*index].share ? BoundaryKind::outflow : BoundaryKind::dirichlet;
    })
  {
    DUNE_THROW_IF(!(viscosity > 0. && profile_exponent > 0. && flow_rate_.period > 0.),
                  Dune::RangeError,
                  "viscosity, profile exponent and period have to be positive!");
    DUNE_THROW_IF(std::none_of(openings_.begin(), openings_.end(), [](const auto& o) { return !o.share; }),
                  Dune::RangeError,
                  "There has to be an opening without a prescribed share!");
  }

  std::string name() const final
  {
    return "branched_vessel";
  }

  double viscosity() const final
  {
    return nu_;
  }

  const BoundaryInfoType& boundary_info() const final
  {
    return boundary_info_;
  }

  bool pure_dirichlet() const final
  {
    return false;
  }

  double flow_rate(const double t) const
  {
    return flow_rate_(t);
  }

  const std::vector<VesselOpening>& openings() const
  {
    return openings_;
  }

  /// \brief Index of the opening that contains the center x of a boundary face, nothing for the walls.
  std::optional<size_t> opening(const DomainType& x) const
  {
    return find_opening(openings_, x, tol_);
  }

  VectorLambdaType force() const final
  {
    return [](const DomainType& /*x*/, const double /*t*/) { return VelocityValueType(0.); };
  }

  VectorLambdaType dirichlet() const final
  {
    return
        [openings = openings_, tol = tol_, flow_rate = flow_rate_, n = exponent_](const DomainType& x, const double t) {
          VelocityValueType g(0.);
          const auto index = find_opening(openings, x, tol);
          if (index && openings[*index].share) {
            const auto& opening = openings[*index];
            const double R = opening.radius;
            const double mean_velocity = *opening.share * flow_rate(t) / (M_PI * R * R);
            const double r = std::min((x - opening.center).two_norm() / R, 1.);
            g.axpy(mean_velocity * (n + 2.) / n * (1. - std::pow(r, n)), opening.normal);
          }
          return g;
        };
  }

  VectorLambdaType initial_velocity() const final
  {
    return [](const DomainType& /*x*/, const double /*t*/) { return VelocityValueType(0.); };
  }

private:
  static std::vector<VesselOpening> normalized(std::vector<VesselOpening> openings)
  {
    for (auto& opening : openings) {
      DUNE_THROW_IF(!(opening.radius > 0. && opening.normal.two_norm() > 0.),
                    Dune::RangeError,
                    "opening '" << opening.name << "' needs a positive radius and a normal!");
      opening.normal /= opening.normal.two_norm();
    }
    return openings;
  }

  static std::optional<size_t>
  find_opening(const std::vector<VesselOpening>& openings, const DomainType& x, const double tol)
  {
    for (size_t ii = 0; ii < openings.size(); ++ii) {
      const auto difference = x - openings[ii].center;
      const double R = openings[ii].radius;
      if (std::abs(difference * openings[ii].normal) < tol * R && difference.two_norm() < (1. + tol) * R)
        return ii;
    }
    return std::nullopt;
  }

  const std::vector<VesselOpening> openings_;
  const double nu_;
  const InflowWaveform flow_rate_;
  const double exponent_;
  const double tol_;
  const BoundaryInfoType boundary_info_;
}; // class BranchedVesselProblem


} // namespace Dune::GDT::NavierStokes

#endif // DUNE_LDG_NS_TESTCASES_BRANCHED_VESSEL_HH
