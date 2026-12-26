# This file is part of the dune-ldg-ns project:
#   https://github.com/dune-gdt/dune-ldg-ns
# License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
#      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
#          with "runtime exception" (http://www.dune-project.org/license.html)
# Authors:
#   René Fritze (2026)
"""Geometry, meshes, solver runs and output files for stented_artery.ipynb.

Lengths are in mm, times in s. Pressures and tractions are kinematic (divided by the density) in mm^2/s^2, multiply them by
solver_runs.PASCAL * density [kg/m^3] to get Pa.
"""

import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from solver_runs import run_cached

_gmsh_lock = threading.Lock()  # gmsh has a global state


@dataclass(frozen=True)
class Artery:
    """Longitudinal section of an artery, 0 < x < length, with plaque on the lower wall and optional stent struts."""

    diameter: float = 3.0
    length: float = 40.0
    plaque_center: float = 13.5
    plaque_length: float = 9.0
    stenosis: float = 0.0  # part of the diameter blocked by the plaque
    stent_length: float = 0.0  # 0: no stent
    strut_spacing: float = 1.0
    strut_size: float = 0.1  # the struts are square and lie on the wall

    def lower_wall(self, x):
        s = (np.asarray(x, dtype=float) - self.plaque_center) / self.plaque_length
        bump = np.where(np.abs(s) < 0.5, np.cos(np.pi * s) ** 2, 0.0)
        return self.stenosis * self.diameter * bump

    def upper_wall(self, x):
        return np.full_like(np.asarray(x, dtype=float), self.diameter)

    def strut_positions(self):
        if self.stent_length <= 0:
            return np.array([])
        n = int(round(self.stent_length / self.strut_spacing))
        offsets = (np.arange(n + 1) - n / 2) * self.strut_spacing
        return self.plaque_center + offsets

    def is_lower(self, x, y):
        """True for points of the lower wall, including its struts."""
        return np.asarray(y) < 0.5 * (self.lower_wall(x) + self.upper_wall(x))

    def is_strut(self, x, y):
        """True for the faces of struts, given the centers of wall faces."""
        x, y = np.asarray(x), np.asarray(y)
        height = np.minimum(
            np.abs(y - self.lower_wall(x)), np.abs(self.upper_wall(x) - y)
        )
        return (self.stent_length > 0) & (height > 0.05 * self.strut_size)

    def _wall(self, height, inward, h_wall, h_fine, h_strut):
        """Vertices of one wall from x = 0 to x = length and the mesh size at each of them."""
        struts = self.strut_positions()
        half = 0.5 * self.strut_size
        treated = 0.5 * max(self.plaque_length, self.stent_length) + self.diameter / 2
        # everything between the struts: fine near the plaque and stent, finer next to a strut
        points = []

        def add_section(x0, x1, end0, end1):
            x = x0
            while x < x1 - 1e-12:
                points.append((x, float(height(x))))
                h = h_fine if abs(x - self.plaque_center) < treated else h_wall
                if end0:
                    h = min(h, h_strut + 0.4 * (x - x0))
                if end1:
                    h = min(h, h_strut + 0.4 * max(x1 - x - h, 0.0))
                if x1 - x < 1.5 * h:
                    h = x1 - x
                x += h

        start = 0.0
        for k, center in enumerate(struts):
            x0, x1 = center - half, center + half
            add_section(start, x0, k > 0, True)
            a, b = np.array([x0, height(x0)]), np.array([x1, height(x1)])
            tangent = (b - a) / np.linalg.norm(b - a)
            normal = inward * np.array([-tangent[1], tangent[0]]) * self.strut_size
            n = max(int(round(self.strut_size / h_strut)), 1)
            for p, q in [(a, a + normal), (a + normal, b + normal), (b + normal, b)]:
                points.extend(tuple(p + (q - p) * i / n) for i in range(n))
            start = x1
        add_section(start, self.length, len(struts) > 0, False)
        points.append((self.length, float(height(self.length))))
        return np.array(points)

    def outline(self, h_wall=0.3, h_fine=0.15, h_strut=0.05):
        """Vertices of the lower and the upper wall, one mesh edge between consecutive vertices."""
        lower = self._wall(self.lower_wall, 1.0, h_wall, h_fine, h_strut)
        upper = self._wall(self.upper_wall, -1.0, h_wall, h_fine, h_strut)
        return lower, upper

    def write_mesh(self, filename, refine=1.0, h_core=0.4):
        """Writes a triangular MSH 2.2 mesh, all mesh sizes are divided by refine. Returns the number of triangles."""
        import gmsh

        lower, upper = self.outline(*(h / refine for h in (0.3, 0.15, 0.05)))
        gmsh.initialize(interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
            gmsh.option.setNumber("Mesh.Algorithm", 6)
            vertices = np.vstack([lower, upper[::-1]])
            edges = np.linalg.norm(vertices - np.roll(vertices, 1, axis=0), axis=1)
            sizes = np.minimum(edges, np.roll(edges, -1))

            def mesh_size(dim, tag, x, y, z, lc):
                # grows with the distance to the wall
                distances = np.hypot(vertices[:, 0] - x, vertices[:, 1] - y)
                return min(h_core / refine, np.min(sizes + 0.3 * distances))

            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.model.mesh.setSizeCallback(mesh_size)
            tags = [gmsh.model.geo.addPoint(x, y, 0.0) for x, y in vertices]
            lines = []
            for i, tag in enumerate(tags):
                lines.append(gmsh.model.geo.addLine(tag, tags[(i + 1) % len(tags)]))
                is_wall = i not in (len(lower) - 1, len(tags) - 1)
                n = 1 if is_wall else round(self.diameter / (0.3 / refine))
                gmsh.model.geo.mesh.setTransfiniteCurve(lines[-1], n + 1)
            loop = gmsh.model.geo.addCurveLoop(lines)
            surface = gmsh.model.geo.addPlaneSurface([loop])
            gmsh.model.geo.synchronize()
            gmsh.model.addPhysicalGroup(2, [surface], 1)
            gmsh.model.mesh.generate(2)
            num_triangles = len(gmsh.model.mesh.getElementsByType(2)[0])
            gmsh.write(str(filename))
        finally:
            gmsh.finalize()
        return num_triangles


@dataclass(frozen=True)
class Run:
    """The output files of one run of ldg_ns_vessel."""

    artery: Artery
    directory: Path
    num_triangles: int

    def history(self):
        import pandas as pd

        return pd.read_csv(self.directory / "flow.csv")

    def wall(self):
        """Traction on every wall face, wss is its component along the wall, positive in the main flow direction."""
        import pandas as pd

        wall = pd.read_csv(self.directory / "flow_wall.csv")
        wall["lower"] = self.artery.is_lower(wall.x, wall.y)
        wall["strut"] = self.artery.is_strut(wall.x, wall.y)
        sign = np.where(wall.lower, 1.0, -1.0)
        wall["wss"] = sign * (
            wall.traction_y * wall.normal_x - wall.traction_x * wall.normal_y
        )
        return wall

    def field(self, index=-1):
        """The flow at one of the output times as nodal values of a triangulation, see read_vtu()."""
        files = sorted(self.directory.glob("flow-*.vtu"))
        return read_vtu(files[index])


def read_vtu(filename):
    """Reads quadratic cells as matplotlib triangulation (4 triangles per cell), velocity and pressure.

    The solution is discontinuous between the cells. For plotting, the values at coinciding points are averaged.
    """
    import pyvista
    from matplotlib.tri import Triangulation

    grid = pyvista.read(filename)
    cells = grid.cells.reshape(-1, 7)[:, 1:]
    points = np.asarray(grid.points)[:, :2]
    _, index, inverse, counts = np.unique(
        np.round(points / 1e-4).astype(np.int64),
        axis=0,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    inverse = inverse.ravel()

    def average(values):
        return np.bincount(inverse, weights=values) / counts

    split = [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]
    triangles = inverse[cells[:, split].reshape(-1, 3)]
    triangulation = Triangulation(*points[index].T, triangles)
    velocity = np.asarray(grid.point_data["velocity"])
    u = np.column_stack([average(velocity[:, i]) for i in range(2)])
    return triangulation, u, average(np.asarray(grid.point_data["pressure"]).ravel())


def longest_run(selected, lengths):
    """Largest total length of consecutive selected faces."""
    longest = current = 0.0
    for is_selected, length in zip(selected, lengths):
        current = current + length if is_selected else 0.0
        longest = max(longest, current)
    return longest


def solve(artery, options, results, refine=1.0):
    """Meshes the artery and runs ldg_ns_vessel, or returns the results of an identical earlier run.

    options are parameters of the solver, see src/vessel.ini, e.g. {"timestepping.dt": 0.01}.
    """

    def write_mesh(filename):
        with _gmsh_lock:
            return artery.write_mesh(filename, refine)

    options = options | {
        "problem.height": artery.diameter,
        "problem.length": artery.length,
    }
    geometry = asdict(artery) | {"refine": refine}
    directory, num_triangles = run_cached(
        "vessel", options, geometry, write_mesh, results
    )
    return Run(artery, directory, num_triangles)
