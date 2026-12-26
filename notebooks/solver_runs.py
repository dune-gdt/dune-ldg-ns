# This file is part of the dune-ldg-ns project:
#   https://github.com/dune-gdt/dune-ldg-ns
# License: Dual licensed as BSD 2-Clause License (http://opensource.org/licenses/BSD-2-Clause)
#      or  GPL-2.0+ (http://opensource.org/licenses/gpl-license)
#          with "runtime exception" (http://www.dune-project.org/license.html)
# Authors:
#   René Fritze (2026)
"""Runs the solvers of this repository for the notebooks and keeps their results."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PASCAL = 1e-6  # (mm^2/s^2) * (kg/m^3) in Pa, the solvers divide pressure and traction by the density


def find_solver(name):
    """The executable: $LDG_NS_BIN_DIR, a build tree of this repository or the PATH."""
    directories = [
        os.environ.get("LDG_NS_BIN_DIR"),
        ROOT / "build" / "release" / "src",
        ROOT / "build-standalone",
    ]
    for directory in directories:
        if directory and (Path(directory) / name).is_file():
            return (Path(directory) / name).resolve()
    if path := shutil.which(name):
        return Path(path).resolve()
    raise FileNotFoundError(
        f"{name} not found: build this repository (see README.md) or set $LDG_NS_BIN_DIR"
    )


def _normalized(value):
    """The same key for 1 and 1.0."""
    if isinstance(value, dict):
        return {str(key): _normalized(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalized(item) for item in value]
    if isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


@contextmanager
def _locked(filename):
    """Only one process or thread at a time, the others wait."""
    with open(filename, "w") as file:
        fcntl.flock(
            file, fcntl.LOCK_EX
        )  # released when all processes that hold the file have closed it
        yield file.fileno()


def run_cached(solver, options, geometry, write_mesh, results, threads=1):
    """Runs a solver in a directory of its own, or returns the directory of an identical earlier run.

    solver is the name of the executable without "ldg_ns_", whose defaults are in src/<solver>.ini, options overrides them.
    geometry describes the mesh that write_mesh(filename) creates. Returns the directory and what write_mesh returned.
    """
    owned = {"grid.filename": "mesh.msh", "output.name": "flow"}
    if clash := owned.keys() & options.keys():
        raise ValueError(f"{', '.join(sorted(clash))} cannot be changed")
    executable = find_solver(f"ldg_ns_{solver}")
    ini = ROOT / "src" / f"{solver}.ini"
    key = {
        "geometry": _normalized(geometry),
        "options": _normalized(options),
        # run again after changes of the solver
        "solver": hashlib.sha256(executable.read_bytes()).hexdigest(),
        "ini": hashlib.sha256(ini.read_bytes()).hexdigest(),
    }
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    directory = Path(results).resolve() / f"{solver}-{digest}"
    finished = directory / "finished.json"
    directory.parent.mkdir(parents=True, exist_ok=True)
    with _locked(directory.with_suffix(".lock")) as lock:
        if not finished.is_file():
            shutil.rmtree(directory, ignore_errors=True)
            directory.mkdir()
            mesh_info = write_mesh(directory / "mesh.msh")
            command = [str(executable), str(ini)]
            for name, value in (options | owned).items():
                command += [f"-{name}", str(value)]
            with open(directory / "log.txt", "w") as log:
                code = subprocess.run(
                    command,
                    cwd=directory,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=os.environ | {"OPENBLAS_NUM_THREADS": str(threads)},
                    pass_fds=[lock],  # keeps the lock if only this process is killed
                ).returncode
            if code != 0:
                tail = (directory / "log.txt").read_text()[-2000:]
                raise RuntimeError(f"{' '.join(command)} failed:\n{tail}")
            # finished.json only ever exists as a whole
            partial = directory / "finished.json.part"
            partial.write_text(json.dumps(key | {"mesh_info": mesh_info}))
            partial.replace(finished)
    return directory, json.loads(finished.read_text())["mesh_info"]
