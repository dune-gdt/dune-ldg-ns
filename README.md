# dune-ldg-ns

Local discontinuous Galerkin (LDG) discretization of the incompressible Navier–Stokes equations in 2D and 3D, with a
monolithic **fractional-step θ** time integrator. It is a DUNE module on top of
[dune-gdt](https://github.com/dune-gdt/dune-gdt) (`main`).

* LDG fluxes after Cockburn–Kanschat–Schötzau: central or β-switched $\hat u$, $C_{11}=\nu\eta/h_F$, and equal
  treatment of every velocity component through scalar blocks.
* Skew-symmetric, upwinded DG convection that is coercive for any linearization velocity. Picard (Oseen) iteration.
* FS-θ (θ = 1 − √2/2), Crank–Nicolson, backward Euler and one-step θ, all through the same substep code. Second-order
  pressure recovery.
* Weak Dirichlet and do-nothing outflow boundaries, and drag/lift from the consistent LDG traction.
* Test cases: Taylor–Green (2D, 3D), Kovasznay (2D steady), DFG 2D-2 / 2D-3.

The formulation, algorithm, architecture, validation results and roadmap are in **[doc/design.md](doc/design.md)**.
The design document and the notebooks are also online: **<https://dune-gdt.github.io/dune-ldg-ns/>**.

## Validation (summary)

| test | result |
|---|---|
| Kovasznay Re = 40, $Q_1/Q_0$, $Q_2/Q_1$ | $L^2$ EOC $u$: 1.99 / 3.00, $p$: 1.08 / 2.13 |
| Extended (on demand): triangles, outflow, 3D, unsteady | spatial EOC $u$: $\approx k+1$, $p$: $\approx k$ for $k=1,2$ |
| Taylor–Green 2D, FS-θ, $Q_2/Q_1$ | temporal EOC $u$: 2.07; recovered $p$: 1.69 (pre-asymptotic); multiplier $\lambda$: 1.03 |
| Taylor–Green 3D ($z$-invariant) | runs, $\|Bu-g_B\|\approx 10^{-15}$ |
| FS-θ coefficients | identities, 2nd order with forcing, $\lvert R(-\infty)\rvert = 1/\sqrt2$ |
| DFG 2D-3 | smoke run on a crude mesh only, see below |

## Layout

```
dune/ldg-ns/        headers (integrands, operator, saddle point solver, time stepper, test cases, tools)
test/               gtest binaries: fstheta_coefficients, kovasznay, taylor_green, vessel, branched_vessel,
                    extended_convergence (on demand)
src/                examples: ldg_ns_taylor_green (+ taylor_green.ini), ldg_ns_dfg_cylinder (+ dfg_2d_2.ini, dfg_2d_3.ini),
                    ldg_ns_vessel (+ vessel.ini), ldg_ns_branched_vessel (+ branched_vessel.ini)
notebooks/          stented_artery.ipynb (2D), aortic_arch.ipynb (3D)
grids/              dfg-cylinder-2d.geo (gmsh)
.github/            CI workflows, pinned dune-gdt commit
doc/design.md       design spec
docs/               Sphinx documentation (design spec and notebooks)
dev/standalone/     standalone development build (no vcpkg), see below
dev/tools/          dfg_mesh.py (crude DFG mesh without gmsh, smoke tests only)
```

## Building as a DUNE module (on top of a dune-gdt build)

dune-gdt `main` builds with CMake presets and vcpkg (see its `AGENTS.md`). Build dune-gdt first, then point this module
at that build tree and reuse dune-gdt's vcpkg installation. [`.github/dune-gdt-ref`](.github/dune-gdt-ref) holds the
dune-gdt commit that CI builds against. dune-gdt's optional feature `vtk` is required, it provides dune-vtk:

```bash
git clone https://github.com/dune-gdt/dune-ldg-ns.git
git clone https://github.com/dune-gdt/dune-gdt.git

# 1. dune-gdt
cd dune-gdt
git checkout "$(cat ../dune-ldg-ns/.github/dune-gdt-ref)"
cmake --preset=release -DVCPKG_MANIFEST_FEATURES="alberta;uggrid;vtk"
cmake --build --preset=release -- -j"$(( $(nproc) - 1 ))"
cd ..

# 2. dune-ldg-ns
export DUNE_GDT_DIR=$PWD/dune-gdt DUNE_GDT_PRESET=release
cd dune-ldg-ns
cmake --preset=release
cmake --build --preset=release
ctest --preset=release --parallel 4
```

All validation numbers above come from the standalone build below.

### Extended tests

`test/extended_convergence.cc` has further grid convergence studies: distorted triangles, outflow, 3D and unsteady flow
([doc/design.md §5.4](doc/design.md#54-extended-convergence-tests-on-demand)). They are not part of the default build, the
regular `ctest` run or CI. After the steps above, run them with:

```bash
cmake --build --preset=extended
ctest --preset=extended --verbose --parallel 4
```

Compiling takes about 3 min, running them another 2–3 min on 4 cores with UMFPACK, with up to 4 GB of memory in total. To run
them in CI, start the "Build and Test" workflow by hand and check `extended_tests`.

## CI

`.github/workflows/build.yml` runs the steps above, `pre-commit` and the documentation build on every pull request and push to `main`. Its
`CI gate` job is the one check that branch protection should require. To move to a newer dune-gdt, change
`.github/dune-gdt-ref`.

## Documentation

```bash
uv run --project docs python -m sphinx -W -b html docs/source build/docs_html
```

This needs no DUNE installation. The notebooks are not executed, the pages show the results stored in them. After changes to the solver
that affect these results, run the notebooks again. Pushes to `main` publish the pages on GitHub Pages.

## Standalone development build

`dev/standalone/CMakeLists.txt` compiles dune-xt's sources from a dune-gdt checkout into a static library. It links
DUNE 2.10 core modules, dune-alugrid and dune-vtk, oneTBB, Eigen 3.4, Boost 1.86 and googletest, all installed or checked out
by hand. `dev/standalone/config.h` replaces the generated `config.h`. The exact commits are listed in
[doc/design.md §9](doc/design.md#9-pinned-versions).

```bash
cmake -S dev/standalone -B build-standalone -G Ninja \
  -DDUNE_GDT_SOURCE_DIR=... -DDUNE_PREFIX=... -DBOOST_INCLUDE_DIR=... -DBOOST_SOURCE_DIR=... \
  -DEIGEN3_INCLUDE_DIR=... -DGTEST_SOURCE_DIR=...
cmake --build build-standalone -j2
cd build-standalone && ./test_fstheta_coefficients && ./test_kovasznay && ./test_taylor_green
```

Runtimes (2 cores, Release): `test_kovasznay` ≈ 5 min, `test_taylor_green` ≈ 3–4 min. The temporal study can be
narrowed with `DUNE_LDG_NS_TG_SCHEMES=fs-theta` and `DUNE_LDG_NS_TG_TIME_STEPS=0.2,0.1,0.05`.

## Example with an analytical solution

```bash
./ldg_ns_taylor_green taylor_green.ini
```

This computes the decaying 2D Taylor–Green vortex, prints the $L^2$ errors and writes the time series
`taylor_green_2d.pvd`. Open it in ParaView to compare the fields `velocity` and `pressure` with the analytical solution
in `velocity_exact` and `pressure_exact`.

The files contain Lagrange cells of the velocity's polynomial order. $u_h$ and, unless `pressure_order` is larger, $p_h$
are stored exactly (in single precision), including the jumps between the elements. ParaView splits such cells into linear pieces for
drawing. Increase *Nonlinear Subdivision Level* in the properties of the data set if that is too coarse.

## DFG benchmarks

```bash
gmsh -2 -format msh22 -setnumber h 0.02 -setnumber hc 0.005 grids/dfg-cylinder-2d.geo -o dfg-cylinder-2d.msh
./ldg_ns_dfg_cylinder dfg_2d_3.ini -grid.filename dfg-cylinder-2d.msh -timestepping.dt 0.005
```

This writes `t, c_D, c_L, Δp, Picard iterations` per macro step as CSV. Add `-output.vtk_every 10` to write velocity and
pressure of every 10th step as the time series `dfg_2d_3.pvd`. Reference values (Schäfer–Turek 1996,
John 2004, FEATFLOW) are in [doc/design.md §5.3](doc/design.md#53-dfg-2d-2--2d-3-schäferturek-1996).
**No quantitative DFG results yet**, because gmsh was not available during development. A smoke run of 2D-3 used a crude
Delaunay mesh (`dev/tools/dfg_mesh.py --h 0.05 --hc 0.012`: 895 triangles, affine cylinder), $Q_2/Q_1$, FS-θ with
$K=0.05$, and recovered pressure. It ran in 25 min on 1 core, with ≤ 8 Picard iterations per substep:

| quantity | smoke run | reference (John 2004) |
|---|---|---|
| $c_{D,\max}$ ($t$) | 2.982 (3.95) | 2.950921575 (3.93625) |
| $c_{L,\max}$ ($t$) | 0.234 (6.00) | 0.47795 (5.693125) |
| $\Delta p(8)$ | −0.1080 | −0.1116 |

Drag and Δp are already in the right range. Lift is far too small and too late, which is the known symptom of an
under-resolved wake and a coarse $K$. These numbers are not a benchmark result. (This run used the code before the
review fixes in §7 of the design doc: quadrature order of the $G_j$ volume term, and re-analysis in the sparse LU.)

## Notebooks: blood flow

* [`notebooks/stented_artery.ipynb`](notebooks/stented_artery.ipynb) compares the flow in a coronary artery with a plaque, in the same
  artery with a stent and in a healthy one (planar model): pressure drop, velocity and wall shear stress, steady and pulsatile.
* [`notebooks/aortic_arch.ipynb`](notebooks/aortic_arch.ipynb) computes one heartbeat in a 3D model of the aortic arch with the first part
  of its three branches. The VTK output is visualized with pyvista, also with
  [3D views to rotate in the browser](https://dune-gdt.github.io/dune-ldg-ns/notebooks/aortic_arch.html).

The results are stored in the notebooks, so they can be read without running them. To run them, build dune-gdt with the
additional vcpkg feature `umfpack` (i.e. `-DVCPKG_MANIFEST_FEATURES="alberta;uggrid;umfpack;vtk"`) and then this module as described above.
Without that feature, set `LDG_NS_LINEAR_SOLVER=sparselu` for the first notebook. The second one works, too, but factorizing the
pressure matrix takes many minutes. Then:

```bash
cd notebooks
pip install -r requirements.txt
jupyter lab
```

The notebooks look for the executables in `build/release/src`. Set `LDG_NS_BIN_DIR` if they are somewhere else. pyvista needs OpenGL,
on a machine without display install OSMesa or EGL (`libosmesa6` or `libegl1` on Debian and Ubuntu).

## License

Dual licensed under the BSD 2-Clause License and GPL-2.0+ with runtime exception, like dune-gdt.
