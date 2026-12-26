# This file is part of the dune-ldg-ns project:
#   https://github.com/dune-gdt/dune-ldg-ns
# License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
#      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
#          with "runtime exception" (http://www.dune-project.org/license.html)
# Authors:
#   René Fritze (2026)
"""Geometry, mesh and output files of the aortic arch for aortic_arch.ipynb.

Lengths are in mm, times in s. Coordinates: x points to the left side of the patient, y to the back and z to the head.
"""

from dataclasses import asdict, dataclass

import numpy as np

from solver_runs import run_cached


@dataclass(frozen=True)
class Tube:
    """A tube along a smooth curve through the points, with the given radii at the points."""

    points: tuple
    radii: tuple
    sections: int  # number of circles the surface interpolates

    def circles(self):
        """Center, unit tangent and radius of the circles."""
        from scipy.interpolate import CubicSpline

        points = np.array(self.points, dtype=float)
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(lengths)])
        curve, radius = CubicSpline(s, points), CubicSpline(s, self.radii)
        t = np.linspace(0, s[-1], self.sections)
        tangents = curve(t, 1)
        tangents /= np.linalg.norm(tangents, axis=1)[:, None]
        return curve(t), tangents, radius(t)


# Typical dimensions of an adult: the diameter of the aorta decreases from 30 mm to 21 mm, the arch is 70 mm wide and runs
# from the front right to the back left.
AORTA = Tube(
    points=(
        (0, 0, 0),
        (-4, -3, 20),
        (-2, -1, 42),
        (10, 9, 61),
        (28, 24, 67),
        (44, 38, 56),
        (50, 46, 36),
        (50, 48, 8),
        (47, 48, -30),
    ),
    radii=(15, 15, 14.7, 13.8, 12.8, 12, 11.5, 11, 10.5),
    sections=14,
)
# They start inside the aorta.
BRANCHES = {
    "brachiocephalic": Tube(((6, 6, 57), (2, 4, 80), (-6, 1, 105)), (6.3, 6, 5.8), 5),
    "left_carotid": Tube(((23, 20, 64), (21, 19, 85), (19, 16, 108)), (4, 3.8, 3.7), 5),
    "left_subclavian": Tube(
        ((37, 32, 62), (42, 35, 83), (52, 38, 104)), (4.8, 4.6, 4.5), 5
    ),
}


def openings():
    """Center, outer normal and radius of the planar ends."""
    centers, tangents, radii = AORTA.circles()
    result = {
        "inlet": (centers[0], -tangents[0], radii[0]),
        "descending": (centers[-1], tangents[-1], radii[-1]),
    }
    for name, tube in BRANCHES.items():
        centers, tangents, radii = tube.circles()
        result[name] = (centers[-1], tangents[-1], radii[-1])
    return result


def write_mesh(filename, size=5.0, elements_per_circle=10, fillet=2.0):
    """Writes a tetrahedral MSH 2.2 mesh of the arch, whose junctions are rounded with the radius fillet.

    size is the largest element size, smaller vessels get elements_per_circle elements on their circumference. Returns
    the number of tetrahedra.
    """
    import gmsh

    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ

        def loft(tube):
            wires = []
            x_axis = np.array([1.0, 0.0, 0.0])
            for center, tangent, radius in zip(*tube.circles()):
                # transport the start of the circles along the curve, so that the surface is not twisted
                x_axis = x_axis - (x_axis @ tangent) * tangent
                x_axis /= np.linalg.norm(x_axis)
                circle = occ.addCircle(
                    *center, radius, zAxis=list(tangent), xAxis=list(x_axis)
                )
                wires.append(occ.addWire([circle]))
            return occ.addThruSections(wires, makeSolid=True)

        aorta = loft(AORTA)
        branches = [solid for tube in BRANCHES.values() for solid in loft(tube)]
        [(_, volume)], _ = occ.fuse(aorta, branches)
        occ.synchronize()
        # the junctions are the only closed curves between two curved surfaces
        junctions = []
        for _, curve in gmsh.model.getEntities(1):
            surfaces, _ = gmsh.model.getAdjacencies(1, curve)
            types = [gmsh.model.getType(2, surface) for surface in surfaces]
            if len(types) == 2 and "Plane" not in types:
                junctions.append(curve)
        if len(junctions) != len(BRANCHES):
            raise RuntimeError(f"found {len(junctions)} junctions")
        [(_, volume)] = occ.fillet([volume], junctions, [fillet])
        occ.synchronize()
        gmsh.model.addPhysicalGroup(3, [volume], 1)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", elements_per_circle)
        gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)
        gmsh.model.mesh.generate(3)
        num_tetrahedra = len(gmsh.model.mesh.getElementsByType(4)[0])
        gmsh.write(str(filename))
    finally:
        gmsh.finalize()
    return num_tetrahedra


def solve(options, shares, results, **mesh):
    """Meshes the arch and runs ldg_ns_branched_vessel, or returns the directory of an identical earlier run.

    options are parameters of the solver, see src/branched_vessel.ini. shares is the prescribed part of the flow for the
    branches, the rest leaves through the descending aorta. mesh are arguments of write_mesh().
    """
    options = dict(options)
    for name, (center, normal, radius) in openings().items():
        options[f"openings.{name}.center"] = " ".join(repr(float(c)) for c in center)
        options[f"openings.{name}.normal"] = " ".join(repr(float(c)) for c in normal)
        options[f"openings.{name}.radius"] = float(radius)
        if name == "inlet":
            options[f"openings.{name}.share"] = -1
        elif name != "descending":
            options[f"openings.{name}.share"] = shares[name]
    geometry = {
        "aorta": asdict(AORTA),
        "branches": {name: asdict(tube) for name, tube in BRANCHES.items()},
        "mesh": mesh,
    }
    return run_cached(
        "branched_vessel",
        options,
        geometry,
        lambda filename: write_mesh(filename, **mesh),
        results,
        threads=4,
    )


def output_times(directory):
    """The times of the files <directory>/flow-<index>.vtu."""
    import pandas as pd

    return pd.read_csv(directory / "flow.csv").t.values


def read_flow(directory, index):
    """The flow at one output time as pyvista grid of linear tetrahedra with continuous velocity and pressure.

    The files contain discontinuous quadratic fields. Every quadratic tetrahedron is split into 8 linear ones and the values at
    coinciding points are averaged, because streamlines and contours need continuous fields.
    """
    import pyvista

    grid = pyvista.read(directory / f"flow-{index:05d}.vtu")
    cells = grid.cells.reshape(-1, 11)[:, 1:]
    points = np.asarray(grid.points, dtype=float)
    _, first, inverse, counts = np.unique(
        np.round(points / 1e-3).astype(np.int64),
        axis=0,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    inverse = inverse.ravel()
    # points 0-3 are the corners, 4-9 the midpoints of the edges 01, 12, 20, 03, 13, 23
    split = [
        [0, 4, 6, 7],
        [4, 1, 5, 8],
        [6, 5, 2, 9],
        [7, 8, 9, 3],
        [4, 9, 5, 6],
        [4, 9, 6, 7],
        [4, 9, 7, 8],
        [4, 9, 8, 5],
    ]
    tetrahedra = inverse[cells[:, split].reshape(-1, 4)]
    result = pyvista.UnstructuredGrid(
        {pyvista.CellType.TETRA: tetrahedra}, points[first]
    )
    for name in ("velocity", "pressure"):
        values = np.asarray(grid.point_data[name], dtype=float).reshape(len(points), -1)
        average = np.column_stack(
            [np.bincount(inverse, weights=column) / counts for column in values.T]
        )
        result.point_data[name] = average if average.shape[1] > 1 else average[:, 0]
    return result


def read_wall(directory, index):
    """The wall at one output time as pyvista surface with the cell data traction, wss (vectors) and area."""
    import pandas as pd
    import pyvista

    wall = pd.read_csv(directory / "flow_wall.csv")
    wall = wall[wall.t == output_times(directory)[index]]
    grid = pyvista.read(directory / f"flow-{index:05d}.vtu")
    corners = grid.cells.reshape(-1, 11)[:, 1:5]
    points, inverse = np.unique(
        np.round(np.asarray(grid.points, dtype=float), 3), axis=0, return_inverse=True
    )
    tetrahedra = inverse.ravel()[corners]
    # faces that belong to one tetrahedron only
    faces = tetrahedra[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
    _, first, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    faces = faces[first[counts == 1]]
    centers = points[faces].mean(axis=1)

    # the wall faces of the solver in the order of these faces, the others belong to the openings
    from scipy.spatial import cKDTree

    distance, face = cKDTree(wall[["x", "y", "z"]].values).query(centers)
    on_wall = distance < 1e-2
    if on_wall.sum() != len(wall):
        raise RuntimeError("the faces of flow_wall.csv do not match the grid")
    wall = wall.iloc[face[on_wall]]
    faces = faces[on_wall]
    normals = wall[["normal_x", "normal_y", "normal_z"]].values
    # orient the triangles like the outer normals
    edges = np.diff(points[faces], axis=1)
    flipped = np.sum(np.cross(edges[:, 0], edges[:, 1]) * normals, axis=1) < 0
    faces[flipped] = faces[flipped][:, ::-1]
    surface = pyvista.PolyData.from_regular_faces(points, faces)
    traction = wall[["traction_x", "traction_y", "traction_z"]].values
    normal_part = np.sum(traction * normals, axis=1)[:, None] * normals
    surface.cell_data["traction"] = traction
    surface.cell_data["wss"] = traction - normal_part
    surface.cell_data["area"] = wall.area.values
    return surface.clean()
