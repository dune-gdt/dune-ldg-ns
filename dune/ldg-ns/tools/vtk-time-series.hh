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

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <dune/grid/io/file/vtk/common.hh>
#include <dune/grid/io/file/vtk/subsamplingvtkwriter.hh>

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
  /// \param path              Name of the output, may contain a directory (created if missing).
  /// \param subsampling_level Every element is refined this often in the output, to resolve higher order functions.
  VtkTimeSeries(const GV& grid_view, const std::filesystem::path& path, const int subsampling_level = 2)
    : grid_view_(grid_view)
    , directory_(path.has_parent_path() ? path.parent_path() : std::filesystem::path("."))
    , name_(path.filename().string())
    , writer_(grid_view_, refinementLevels(subsampling_level))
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

  /**
   * \brief Writes all functions added since the last write().
   *
   * If this throws, the collection stays as it was before and the functions are dropped.
   */
  void write(const double time)
  {
    std::ostringstream name;
    name << name_ << "-" << std::setfill('0') << std::setw(5) << datasets_.size();
    std::string file;
    try {
      std::filesystem::create_directories(directory_);
      file = writer_.write((directory_ / name.str()).string(), VTK::appendedraw);
    } catch (...) {
      writer_.clear();
      throw;
    }
    writer_.clear();
    // readers resolve the file names relative to the collection
    datasets_.emplace_back(time, std::filesystem::path(file).filename().string());
    if (grid_view_.comm().rank() != 0)
      return;
    try {
      write_collection();
    } catch (...) {
      datasets_.pop_back();
      throw;
    }
  } // ... write(...)

private:
  void write_collection() const
  {
    // replace the previous collection only once the new one is complete
    const auto path = directory_ / (name_ + ".pvd");
    auto temporary_path = path;
    temporary_path += ".tmp";
    std::ofstream pvd;
    pvd.exceptions(std::ios_base::badbit | std::ios_base::failbit);
    pvd.open(temporary_path);
    pvd << std::setprecision(12) << "<?xml version=\"1.0\"?>\n"
        << "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"" << VTK::getEndiannessString() << "\">\n"
        << "<Collection>\n";
    for (const auto& [time, file] : datasets_)
      pvd << "<DataSet timestep=\"" << time << "\" group=\"\" part=\"0\" name=\"\" file=\"" << file << "\"/>\n";
    pvd << "</Collection>\n</VTKFile>\n";
    pvd.close(); // the destructor would swallow errors
    std::filesystem::rename(temporary_path, path);
  }

  const GV grid_view_;
  const std::filesystem::path directory_;
  const std::string name_;
  SubsamplingVTKWriter<GV> writer_;
  std::vector<std::pair<double, std::string>> datasets_;
}; // class VtkTimeSeries


} // namespace NavierStokes
} // namespace GDT
} // namespace Dune

#endif // DUNE_LDG_NS_TOOLS_VTK_TIME_SERIES_HH
