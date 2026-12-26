// This file is part of the dune-ldg-ns project:
//   https://github.com/dune-gdt/dune-ldg-ns
// Copyright 2026 dune-ldg-ns developers and contributors. All rights reserved.
// License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
//      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
//          with "runtime exception" (http://www.dune-project.org/license.html)
// Authors:
//   René Fritze (2026)

#ifndef DUNE_LDG_NS_TESTCASES_VESSEL_HH
#define DUNE_LDG_NS_TESTCASES_VESSEL_HH

#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include <dune/common/exceptions.hh>

#include "interface.hh"

namespace Dune::GDT::NavierStokes {


/// \brief Mean inflow velocity U(t) = mean * (1 + sum_k cosine[k-1] cos(2 pi k t / period) + sine[k-1] sin(...)).
struct InflowWaveform
{
  double mean = 1.;
  double period = 1.;
  std::vector<double> cosine = {};
  std::vector<double> sine = {};

  double operator()(const double t) const
  {
    const double phase = 2. * M_PI * t / period;
    double factor = 1.;
    for (size_t kk = 0; kk < cosine.size(); ++kk)
      factor += cosine[kk] * std::cos(static_cast<double>(kk + 1) * phase);
    for (size_t kk = 0; kk < sine.size(); ++kk)
      factor += sine[kk] * std::sin(static_cast<double>(kk + 1) * phase);
    return mean * factor;
  }
}; // struct InflowWaveform


/**
 * \brief Planar model of a blood vessel with rigid walls and arbitrary shape between a straight inlet and outlet.
 *
 * The flow enters at x = 0, 0 < y < height, with the parabolic profile (6 U(t) y (height - y) / height^2, 0), and
 * leaves at x = length through a do-nothing boundary. All other boundary faces are no-slip walls. The mesh defines the
 * shape, see notebooks/stented_artery.ipynb.
 */
template <class GV>
class VesselProblem : public ProblemInterface<GV>
{
  using BaseType = ProblemInterface<GV>;

public:
  using BaseType::d;
  using typename BaseType::BoundaryInfoType;
  using typename BaseType::DomainType;
  using typename BaseType::VectorLambdaType;
  using typename BaseType::VelocityValueType;

  static_assert(d == 2, "This is a 2D problem!");

  VesselProblem(const double height,
                const double length,
                const double viscosity,
                InflowWaveform waveform,
                const double geometry_tolerance = 1e-8)
    : height_(height)
    , length_(length)
    , nu_(viscosity)
    , waveform_(std::move(waveform))
    , tol_(geometry_tolerance * length)
    , boundary_info_([outlet = length_ - tol_](const auto& x) {
      return x[0] > outlet ? BoundaryKind::outflow : BoundaryKind::dirichlet;
    })
  {
    DUNE_THROW_IF(!(height > 0. && length > 0. && viscosity > 0. && waveform_.period > 0.),
                  Dune::RangeError,
                  "height, length, viscosity and period have to be positive!");
  }

  std::string name() const final
  {
    return "vessel";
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

  /// \brief The mean velocity at the inlet.
  double mean_inflow_velocity(const double t) const
  {
    return waveform_(t);
  }

  /// \name Classification of boundary faces by their center
  /// \{

  bool on_inlet(const DomainType& x) const
  {
    return x[0] < tol_;
  }

  bool on_outlet(const DomainType& x) const
  {
    return x[0] > length_ - tol_;
  }

  /// \}

  VectorLambdaType force() const final
  {
    return [](const DomainType& /*x*/, const double /*t*/) { return VelocityValueType(0.); };
  }

  VectorLambdaType dirichlet() const final
  {
    return [height = height_, tol = tol_, waveform = waveform_](const DomainType& x, const double t) {
      VelocityValueType g(0.);
      if (x[0] < tol)
        g[0] = 6. * waveform(t) * x[1] * (height - x[1]) / (height * height);
      return g;
    };
  }

  VectorLambdaType initial_velocity() const final
  {
    return [](const DomainType& /*x*/, const double /*t*/) { return VelocityValueType(0.); };
  }

private:
  const double height_;
  const double length_;
  const double nu_;
  const InflowWaveform waveform_;
  const double tol_;
  const BoundaryInfoType boundary_info_;
}; // class VesselProblem


} // namespace Dune::GDT::NavierStokes

#endif // DUNE_LDG_NS_TESTCASES_VESSEL_HH
