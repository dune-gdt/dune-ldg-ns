# This file is part of the dune-ldg-ns project:
#   https://github.com/dune-gdt/dune-ldg-ns
# License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
#      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
#          with "runtime exception" (http://www.dune-project.org/license.html)
# Authors:
#   René Fritze (2026)
"""3D scenes that can be rotated in the browser, in Jupyter and in the documentation.

pyvista exports a scene to a .vtksz file, and trame-vtk turns it into an HTML page that needs no Python kernel. The .vtksz files are part of
the repository because the documentation is built without running the notebooks, so keep them small (less than 500 kB).
"""

from html import escape
from pathlib import Path

import numpy as np
from IPython.display import HTML
from trame_vtk.tools.vtksz2html import embed_data_to_viewer_file


def tubes(lines, scalars, spacing=5.0, radius=0.35, sides=5):
    """Tubes along polylines, with far fewer points than those of pyvista."""
    import pyvista as pv

    points, values, cells, size = [], [], [], 0
    for ids in np.split(lines.lines, _starts(lines.lines))[1:]:
        ids = ids[1:]
        if len(ids) < 2:
            continue
        steps = np.linalg.norm(np.diff(lines.points[ids], axis=0), axis=1)
        length = np.concatenate([[0.0], np.cumsum(steps)])
        positions = np.linspace(0.0, length[-1], int(length[-1] / spacing) + 2)
        points.append(
            np.stack(
                [np.interp(positions, length, x) for x in lines.points[ids].T], axis=1
            )
        )
        values.append(np.interp(positions, length, lines[scalars][ids]))
        cells.append([len(positions), *range(size, size + len(positions))])
        size += len(positions)
    coarse = pv.PolyData(np.concatenate(points), lines=np.concatenate(cells))
    coarse[scalars] = np.concatenate(values)
    return coarse.tube(radius=radius, n_sides=sides)


def _starts(cells):
    """The indices at which the cells start in VTK's list (size, points, size, points, ...)."""
    starts, i = [], 0
    while i < len(cells):
        starts.append(i)
        i += cells[i] + 1
    return starts


def compact(mesh, scalars=None):
    """Drops all data but one field and rounds the numbers, so that the exported file is small."""
    mesh = mesh.copy()
    for data in (mesh.point_data, mesh.cell_data):
        for name in data.keys():
            if name != scalars:
                del data[name]
    mesh.points = _rounded(mesh.points, 1 / 64)
    if scalars is not None:
        mesh[scalars] = _rounded(mesh[scalars], np.abs(mesh[scalars]).max() / 512)
    return mesh


def _rounded(x, unit):
    # multiples of a power of 2 have many zero bits, which compress well
    unit = 2.0 ** np.floor(np.log2(unit))
    return (np.round(np.asarray(x) / unit) * unit).astype(np.float32)


def show_scenes(scenes, directory, name, height=520):
    """Exports plotters, given with their titles, and shows them in one frame with a link for each."""
    directory = Path(directory)
    directory.mkdir(exist_ok=True)
    links = []
    for i, (title, plotter) in enumerate(scenes.items()):
        file = directory / f"{name}-{i}.vtksz"
        plotter.trame.export_vtksz(str(file))
        plotter.close()
        page = file.with_suffix(".html")
        embed_data_to_viewer_file(file.read_bytes(), page)
        links.append((f"{directory.name}/{page.name}", escape(title)))
    buttons = " | ".join(f'<a href="{url}" target="{name}">{t}</a>' for url, t in links)
    return HTML(
        f"<p>{buttons}</p>\n"
        f'<iframe name="{name}" title="{name}" src="{links[0][0]}" loading="lazy" '
        f'style="width: 100%; height: {height}px; border: 1px solid #cccccc"></iframe>'
    )
