// This file is part of the dune-ldg-ns project:
//   https://github.com/dune-gdt/dune-ldg-ns
// Copyright 2026 dune-ldg-ns developers and contributors. All rights reserved.
// License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
//      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
//          with "runtime exception" (http://www.dune-project.org/license.html)
// Authors:
//   René Fritze (2026)

/**
 * VTK output: cells do not share points, so that jumps survive, and errors while writing do not go unnoticed.
 */
#include "config.h"

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <cstdint>
#include <iterator>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

#include <dune/common/exceptions.hh>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/grid/io/file/vtk/function.hh>

#include <dune/vtk/function.hh>
#include <dune/vtk/types.hh>

#include <dune/xt/functions/constant.hh>
#include <dune/xt/functions/grid-function.hh>
#include <dune/xt/grid/gridprovider/cube.hh>
#include <dune/xt/grid/grids.hh>
#include <dune/xt/grid/type_traits.hh>

#include <dune/ldg-ns/tools/discontinuous-lagrange-data-collector.hh>
#include <dune/ldg-ns/tools/vtk-time-series.hh>

using namespace Dune;
using namespace Dune::GDT::NavierStokes;


namespace {


/// \brief x^2 + 100 * (index of the element), jumps across every face.
template <class GV>
class JumpingFunction : public VTKFunction<GV>
{
  using E = typename VTKFunction<GV>::Entity;

public:
  explicit JumpingFunction(const GV& grid_view)
    : grid_view_(grid_view)
  {
  }

  int ncomps() const override
  {
    return 1;
  }

  double
  evaluate(int /*comp*/, const E& element, const FieldVector<typename GV::ctype, GV::dimension>& xi) const override
  {
    return value(element.geometry().global(xi)[0], grid_view_.indexSet().index(element));
  }

  std::string name() const override
  {
    return "jumping";
  }

  static double value(const double x, const std::size_t element_index)
  {
    return x * x + 100. * static_cast<double>(element_index);
  }

private:
  const GV grid_view_;
}; // class JumpingFunction


/// \brief An empty directory below the working directory (the build tree in ctest), removed at the end of the test.
class TemporaryDirectory
{
public:
  TemporaryDirectory()
  {
    std::filesystem::remove_all(path_);
    std::filesystem::create_directories(path_);
  }

  TemporaryDirectory(const TemporaryDirectory&) = delete;
  TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;

  ~TemporaryDirectory()
  {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }

  const std::filesystem::path& path() const
  {
    return path_;
  }

private:
  const std::filesystem::path path_ = "vtk_time_series_output";
}; // class TemporaryDirectory


std::string read(const std::filesystem::path& path)
{
  std::ifstream file(path, std::ios_base::binary);
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}


template <class G>
void check_data_collector(const int order, const std::size_t num_cell_points, const int cell_type)
{
  using GV = typename G::LeafGridView;
  const auto grid = XT::Grid::make_cube_grid<G>(0., 1., 2u);
  const auto grid_view = grid.leaf_view();
  DiscontinuousLagrangeDataCollector<GV> collector(grid_view, order);
  collector.update();
  const auto num_cells = static_cast<std::size_t>(grid_view.size(0));
  ASSERT_EQ(collector.numCells(), num_cells);
  ASSERT_EQ(collector.numPoints(), num_cells * num_cell_points);

  const auto cells = collector.cells();
  ASSERT_EQ(cells.types.size(), num_cells);
  ASSERT_EQ(cells.offsets.size(), num_cells);
  ASSERT_EQ(cells.connectivity.size(), collector.numPoints());
  for (const auto type : cells.types)
    EXPECT_EQ(type, cell_type);
  for (std::size_t ii = 0; ii < cells.connectivity.size(); ++ii)
    EXPECT_EQ(cells.connectivity[ii], static_cast<std::int64_t>(ii));

  const auto points = collector.template points<double>();
  const Vtk::Function<GV> function(std::shared_ptr<const VTKFunction<GV>>(new JumpingFunction<GV>(grid_view)));
  const auto values = collector.template pointData<double>(function);
  ASSERT_EQ(points.size(), 3 * collector.numPoints());
  ASSERT_EQ(values.size(), collector.numPoints());
  std::size_t cell = 0;
  for (const auto& element : elements(grid_view)) {
    EXPECT_EQ(cells.offsets[cell], static_cast<std::int64_t>((cell + 1) * num_cell_points));
    // VTK numbers the vertices of triangles and quadrilaterals counterclockwise, the edge midpoints follow
    if (GV::dimension == 2) {
      const auto point = [&](const std::size_t ii) {
        const auto* const x = &points[3 * (cell * num_cell_points + ii)];
        return FieldVector<double, 2>{x[0], x[1]};
      };
      const auto geometry = element.geometry();
      const std::size_t num_corners = geometry.corners();
      const std::vector<int> corners =
          element.type().isSimplex() ? std::vector<int>{0, 1, 2} : std::vector<int>{0, 1, 3, 2};
      for (std::size_t ii = 0; ii < num_corners; ++ii) {
        const auto corner = geometry.corner(corners[ii]);
        const auto next_corner = geometry.corner(corners[(ii + 1) % num_corners]);
        EXPECT_NEAR((point(ii) - corner).two_norm(), 0., 1e-12);
        if (order == 2)
          EXPECT_NEAR((point(num_corners + ii) - 0.5 * (corner + next_corner)).two_norm(), 0., 1e-12);
      }
    }
    for (std::size_t ii = cell * num_cell_points; ii < (cell + 1) * num_cell_points; ++ii)
      EXPECT_NEAR(values[ii], JumpingFunction<GV>::value(points[3 * ii], grid_view.indexSet().index(element)), 1e-12);
    ++cell;
  }
} // ... check_data_collector(...)


} // namespace


TEST(DiscontinuousLagrangeDataCollector, keeps_jumps_on_quadrilaterals)
{
  check_data_collector<YASP_2D_EQUIDISTANT_OFFSET>(1, 4, Vtk::CellType::LAGRANGE_QUADRILATERAL);
  check_data_collector<YASP_2D_EQUIDISTANT_OFFSET>(2, 9, Vtk::CellType::LAGRANGE_QUADRILATERAL);
}

TEST(DiscontinuousLagrangeDataCollector, keeps_jumps_on_triangles)
{
  check_data_collector<ALU_2D_SIMPLEX_CONFORMING>(1, 3, Vtk::CellType::LAGRANGE_TRIANGLE);
  check_data_collector<ALU_2D_SIMPLEX_CONFORMING>(2, 6, Vtk::CellType::LAGRANGE_TRIANGLE);
}

TEST(DiscontinuousLagrangeDataCollector, keeps_jumps_on_hexahedra)
{
  check_data_collector<YASP_3D_EQUIDISTANT_OFFSET>(2, 27, Vtk::CellType::LAGRANGE_HEXAHEDRON);
}

TEST(DiscontinuousLagrangeDataCollector, rejects_order_zero)
{
  using GV = typename YASP_2D_EQUIDISTANT_OFFSET::LeafGridView;
  const auto grid = XT::Grid::make_cube_grid<YASP_2D_EQUIDISTANT_OFFSET>(0., 1., 1u);
  EXPECT_THROW(DiscontinuousLagrangeDataCollector<GV>(grid.leaf_view(), 0), RangeError);
}


class VtkTimeSeriesTest : public ::testing::Test
{
protected:
  using G = YASP_2D_EQUIDISTANT_OFFSET;
  using GV = typename G::LeafGridView;
  using E = XT::Grid::extract_entity_t<GV>;

  const TemporaryDirectory directory_;
  const XT::Grid::GridProvider<G> grid_ = XT::Grid::make_cube_grid<G>(0., 1., 2u);
  const XT::Functions::GridFunction<E> one_{1.};
};

TEST_F(VtkTimeSeriesTest, writes_files_and_collection)
{
  const auto output = directory_.path() / "new" / "a&b.c";
  VtkTimeSeries<GV> vtk(grid_.leaf_view(), output, 2);
  for (const double t : {0., 0.5}) {
    vtk.add(one_, "one");
    vtk.write(t);
  }
  for (const auto* const file : {"a&b.c-00000.vtu", "a&b.c-00001.vtu"})
    EXPECT_NE(read(directory_.path() / "new" / file).find("Name=\"one\""), std::string::npos) << file;
  const auto pvd = read(directory_.path() / "new" / "a&b.c.pvd");
  EXPECT_NE(pvd.find("timestep=\"0\" group=\"\" part=\"0\" name=\"\" file=\"a&amp;b.c-00000.vtu\""), std::string::npos)
      << pvd;
  EXPECT_NE(pvd.find("timestep=\"0.5\" group=\"\" part=\"0\" name=\"\" file=\"a&amp;b.c-00001.vtu\""),
            std::string::npos)
      << pvd;
}

TEST_F(VtkTimeSeriesTest, reports_failed_writes)
{
  VtkTimeSeries<GV> vtk(grid_.leaf_view(), directory_.path() / "flow", 1);
  // nothing can be written to a file of that name
  std::filesystem::create_directory(directory_.path() / "flow-00000.vtu");
  vtk.add(one_, "one");
  EXPECT_THROW(vtk.write(0.), IOError);
  EXPECT_FALSE(std::filesystem::exists(directory_.path() / "flow.pvd"));
  // the time series can go on, without the function of the failed attempt
  std::filesystem::remove(directory_.path() / "flow-00000.vtu");
  vtk.add(one_, "another");
  vtk.write(1.);
  const auto vtu = read(directory_.path() / "flow-00000.vtu");
  EXPECT_EQ(vtu.find("Name=\"one\""), std::string::npos);
  EXPECT_NE(vtu.find("Name=\"another\""), std::string::npos);
}


int main(int argc, char** argv)
{
  MPIHelper::instance(argc, argv);
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
