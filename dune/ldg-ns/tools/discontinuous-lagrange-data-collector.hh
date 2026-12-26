// This file is part of the dune-ldg-ns project:
//   https://github.com/dune-gdt/dune-ldg-ns
// Copyright 2026 dune-ldg-ns developers and contributors. All rights reserved.
// License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
//      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
//          with "runtime exception" (http://www.dune-project.org/license.html)
// Authors:
//   René Fritze (2026)

#ifndef DUNE_LDG_NS_TOOLS_DISCONTINUOUS_LAGRANGE_DATA_COLLECTOR_HH
#define DUNE_LDG_NS_TOOLS_DISCONTINUOUS_LAGRANGE_DATA_COLLECTOR_HH

#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

#include <dune/common/exceptions.hh>
#include <dune/geometry/type.hh>
#include <dune/grid/common/partitionset.hh>
#include <dune/grid/common/rangegenerators.hh>

#include <dune/vtk/datacollectors/unstructureddatacollector.hh>
#include <dune/vtk/types.hh>
#include <dune/vtk/utility/lagrangepoints.hh>

namespace Dune {
namespace GDT {
namespace NavierStokes {


/**
 * \brief Data collector for dune-vtk: Lagrange cells of arbitrary order, where every cell has its own points.
 *
 * Piecewise polynomials up to the given order are represented exactly, including their jumps. dune-vtk itself only has
 * one or the other: Vtk::LagrangeDataCollector shares the vertices between the cells, Vtk::DiscontinuousDataCollector
 * is linear.
 */
template <class GV>
class DiscontinuousLagrangeDataCollector
  : public Vtk::
        UnstructuredDataCollectorInterface<GV, DiscontinuousLagrangeDataCollector<GV>, Partitions::InteriorBorder>
{
  using BaseType =
      Vtk::UnstructuredDataCollectorInterface<GV, DiscontinuousLagrangeDataCollector<GV>, Partitions::InteriorBorder>;
  using PointSetType = Vtk::LagrangePointSet<typename GV::ctype, GV::dimension>;

public:
  using BaseType::gridView;
  using BaseType::partition;

  DiscontinuousLagrangeDataCollector(const GV& grid_view, const int order)
    : BaseType(grid_view)
    , order_(order)
  {
    DUNE_THROW_IF(order_ < 1, RangeError, "Lagrange cells require order >= 1, not " << order_ << "!");
  }

  /// \name Required by Vtk::DataCollectorInterface and Vtk::UnstructuredDataCollectorInterface.
  /// \{

  void updateImpl()
  {
    point_sets_.clear();
    num_cells_ = 0;
    num_points_ = 0;
    for (const auto& element : elements(gridView(), partition)) {
      const auto [it, is_new] = point_sets_.try_emplace(element.type(), order_);
      if (is_new)
        it->second.build(element.type());
      ++num_cells_;
      num_points_ += it->second.size();
    }
  }

  std::uint64_t numCellsImpl() const
  {
    return num_cells_;
  }

  std::uint64_t numPointsImpl() const
  {
    return num_points_;
  }

  template <class T>
  std::vector<T> pointsImpl() const
  {
    std::vector<T> data;
    data.reserve(3 * num_points_);
    for (const auto& element : elements(gridView(), partition)) {
      const auto geometry = element.geometry();
      for (const auto& point : point_sets_.at(element.type())) {
        const auto x = geometry.global(point.point());
        for (std::size_t ii = 0; ii < 3; ++ii)
          data.push_back(ii < x.size() ? static_cast<T>(x[ii]) : T(0));
      }
    }
    return data;
  } // ... pointsImpl(...)

  Vtk::Cells cellsImpl() const
  {
    Vtk::Cells cells;
    cells.types.reserve(num_cells_);
    cells.offsets.reserve(num_cells_);
    cells.connectivity.reserve(num_points_);
    for (const auto& element : elements(gridView(), partition)) {
      const std::size_t num_cell_points = point_sets_.at(element.type()).size();
      for (std::size_t ii = 0; ii < num_cell_points; ++ii)
        cells.connectivity.push_back(static_cast<std::int64_t>(cells.connectivity.size()));
      cells.offsets.push_back(static_cast<std::int64_t>(cells.connectivity.size()));
      cells.types.push_back(Vtk::CellType(element.type(), Vtk::CellType::LAGRANGE).type());
    }
    return cells;
  } // ... cellsImpl(...)

  template <class T, class GlobalFunction>
  std::vector<T> pointDataImpl(const GlobalFunction& function) const
  {
    std::vector<T> data;
    data.reserve(num_points_ * function.numComponents());
    auto local_function = localFunction(function);
    for (const auto& element : elements(gridView(), partition)) {
      local_function.bind(element);
      for (const auto& point : point_sets_.at(element.type()))
        for (int comp = 0; comp < function.numComponents(); ++comp)
          data.push_back(static_cast<T>(local_function.evaluate(comp, point.point())));
      local_function.unbind();
    }
    return data;
  } // ... pointDataImpl(...)

  /// \}

private:
  const int order_;
  std::map<GeometryType, PointSetType> point_sets_;
  std::uint64_t num_cells_ = 0;
  std::uint64_t num_points_ = 0;
}; // class DiscontinuousLagrangeDataCollector


} // namespace NavierStokes
} // namespace GDT
} // namespace Dune

#endif // DUNE_LDG_NS_TOOLS_DISCONTINUOUS_LAGRANGE_DATA_COLLECTOR_HH
