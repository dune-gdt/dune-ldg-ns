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

#include <dune/common/exceptions.hh>
#include <dune/grid/io/file/vtk/common.hh>
#include <dune/grid/io/file/vtk/function.hh>

#include <dune/vtk/types.hh>
#include <dune/vtk/writers/unstructuredgridwriter.hh>

#include <dune/xt/common/parameter.hh>
#include <dune/xt/functions/base/visualization.hh>
#include <dune/xt/functions/interfaces/grid-function.hh>
#include <dune/xt/grid/type_traits.hh>

#include <dune/ldg-ns/tools/discontinuous-lagrange-data-collector.hh>

namespace Dune {
namespace GDT {
namespace NavierStokes {


/**
 * \brief Writes a time series of grid functions: one <name>-<index>.vtu per time, holding all functions added for that
 *        time, and the collection <name>.pvd, which maps the files to the physical times.
 *
 * The functions are written on Lagrange cells with separate points for every cell, see
 * DiscontinuousLagrangeDataCollector: piecewise polynomials up to the given order are represented exactly, all other
 * functions are interpolated. The data is compressed if dune-vtk was built with zlib.
 *
 * The .pvd file is complete after every write(), so that running computations can be inspected.
 *
\code
VtkTimeSeries<GV> vtk(grid_view, "flow", 2);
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
  using DataCollectorType = DiscontinuousLagrangeDataCollector<GV>;

public:
  /// \param path  Name of the output, may contain a directory (created if missing).
  /// \param order Polynomial order of the cells in the output, at least 1.
  VtkTimeSeries(const GV& grid_view, const std::filesystem::path& path, const int order)
    : grid_view_(grid_view)
    , directory_(path.has_parent_path() ? path.parent_path() : std::filesystem::path("."))
    , name_(path.filename().string())
    , data_collector_(std::make_shared<DataCollectorType>(grid_view_, order))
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
    functions_.push_back(
        std::make_shared<const XT::Functions::VisualizationAdapter<GV, r, 1, double>>(function, name, param));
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
    // the functions are gone afterwards, also if something below throws
    const auto functions = std::exchange(functions_, {});
    Vtk::UnstructuredGridWriter<GV, DataCollectorType> writer(data_collector_, Vtk::FormatTypes::COMPRESSED);
    for (const auto& function : functions)
      writer.addPointData(function);
    std::filesystem::create_directories(directory_);
    const auto vtu_path = directory_ / (name.str() + ".vtu");
    if (grid_view_.comm().size() == 1) {
      // dune-vtk only asserts that it can open the file. This also empties the file of an earlier run, which
      // check_complete() would mistake for the new one. (Parallel runs write other files, one per rank.)
      const std::ofstream vtu(vtu_path);
      DUNE_THROW_IF(!vtu, IOError, "Could not open '" << vtu_path.string() << "'!");
    }
    const std::string file = writer.write(vtu_path.string());
    check_complete(file);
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
  /// \brief dune-vtk ignores errors while writing. An incomplete file lacks the closing tag.
  static void check_complete(const std::string& file)
  {
    static const std::string closing_tag = "</VTKFile>";
    std::ifstream vtu(file, std::ios_base::binary);
    vtu.seekg(-static_cast<std::streamoff>(closing_tag.size()), std::ios_base::end);
    std::string end(closing_tag.size(), ' ');
    vtu.read(end.data(), static_cast<std::streamsize>(end.size()));
    DUNE_THROW_IF(!vtu || end != closing_tag, IOError, "Could not write '" << file << "'!");
  }

  static std::string escape_xml(const std::string& text)
  {
    std::string result;
    for (const char c : text) {
      switch (c) {
        case '&':
          result += "&amp;";
          break;
        case '<':
          result += "&lt;";
          break;
        case '"':
          result += "&quot;";
          break;
        // readers would replace these by spaces
        case '\t':
          result += "&#9;";
          break;
        case '\n':
          result += "&#10;";
          break;
        case '\r':
          result += "&#13;";
          break;
        default:
          result += c;
      }
    }
    return result;
  } // ... escape_xml(...)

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
      pvd << "<DataSet timestep=\"" << time << "\" group=\"\" part=\"0\" name=\"\" file=\"" << escape_xml(file)
          << "\"/>\n";
    pvd << "</Collection>\n</VTKFile>\n";
    pvd.close(); // the destructor would swallow errors
    std::filesystem::rename(temporary_path, path);
  }

  const GV grid_view_;
  const std::filesystem::path directory_;
  const std::string name_;
  const std::shared_ptr<DataCollectorType> data_collector_;
  std::vector<std::shared_ptr<const VTKFunction<GV>>> functions_;
  std::vector<std::pair<double, std::string>> datasets_;
}; // class VtkTimeSeries


} // namespace NavierStokes
} // namespace GDT
} // namespace Dune

#endif // DUNE_LDG_NS_TOOLS_VTK_TIME_SERIES_HH
