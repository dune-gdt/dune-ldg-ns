// This file is part of the dune-ldg-ns project:
//   https://github.com/dune-gdt/dune-ldg-ns
// Copyright 2026 dune-ldg-ns developers and contributors. All rights reserved.
// License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
//      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
//          with "runtime exception" (http://www.dune-project.org/license.html)
// Authors:
//   René Fritze (2026)

#ifndef DUNE_LDG_NS_TOOLS_VTK_TIME_SERIES_HH
#define DUNE_LDG_NS_TOOLS_VTK_TIME_SERIES_HH

#include <memory>
#include <string>

#include <dune/grid/io/file/vtk/subsamplingvtkwriter.hh>
#include <dune/grid/io/file/vtk/vtksequencewriter.hh>

#include <dune/xt/common/parameter.hh>
#include <dune/xt/functions/base/visualization.hh>
#include <dune/xt/functions/interfaces/grid-function.hh>
#include <dune/xt/grid/type_traits.hh>

namespace Dune {
namespace GDT {
namespace NavierStokes {


/**
 * \brief Writes a time series of grid functions: one <name>-<index>.vtu per time, holding all functions added for that
 *        time, and the collection <name>.pvd, which maps the files to the physical times.
 *
 * The .pvd file is complete after every write(), so that running computations can be inspected.
 *
\code
VtkTimeSeries<GV> vtk(grid_view, "flow");
// in every time step:
vtk.add(u_h, "velocity");
vtk.add(p_h, "pressure");
vtk.write(t);
\endcode
 */
template <class GV>
class VtkTimeSeries
{
  using E = XT::Grid::extract_entity_t<GV>;

public:
  /// \param subsampling_level Every element is refined this often in the output, to resolve higher order functions.
  VtkTimeSeries(const GV& grid_view, const std::string& name, const int subsampling_level = 2)
    : writer_(std::make_shared<SubsamplingVTKWriter<GV>>(grid_view, refinementLevels(subsampling_level)), name)
  {
  }

  /**
   * \brief Adds a function to the next write(), param is passed on to its evaluation.
   * \note  Copies of discrete functions only refer to the DoF vector, so function has to stay alive until write().
   */
  template <size_t r>
  void add(const XT::Functions::GridFunctionInterface<E, r>& function,
           const std::string& name,
           const XT::Common::Parameter& param = {})
  {
    writer_.addVertexData(
        std::make_shared<XT::Functions::VisualizationAdapter<GV, r, 1, double>>(function, name, param));
  }

  /// \brief Temporaries would not live until write().
  template <size_t r>
  void add(const XT::Functions::GridFunctionInterface<E, r>&& function,
           const std::string& name,
           const XT::Common::Parameter& param = {}) = delete;

  /// \brief Writes all functions added since the last write().
  void write(const double time)
  {
    writer_.write(time, VTK::appendedraw);
    writer_.clear();
  }

private:
  VTKSequenceWriter<GV> writer_;
}; // class VtkTimeSeries


} // namespace NavierStokes
} // namespace GDT
} // namespace Dune

#endif // DUNE_LDG_NS_TOOLS_VTK_TIME_SERIES_HH
