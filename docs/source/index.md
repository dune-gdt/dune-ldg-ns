# dune-ldg-ns documentation

[dune-ldg-ns](https://github.com/dune-gdt/dune-ldg-ns) solves the incompressible Navier–Stokes equations in 2D and 3D. It combines a
local discontinuous Galerkin (LDG) discretization with a monolithic fractional-step θ time integrator and is a
[DUNE](https://www.dune-project.org/) module on top of [dune-gdt](https://dune-gdt.github.io/dune-gdt/). The
[README](https://github.com/dune-gdt/dune-ldg-ns#readme) explains how to build and run it.

The notebooks show what it can do:

* [](notebooks/stented_artery.ipynb): pressure drop, velocity and wall shear stress in a coronary artery (2D).
* [](notebooks/aortic_arch.ipynb): one heartbeat in the aortic arch and its branches (3D), with
  interactive views.

The [design document](design.md) describes the discretization, the solvers and the validation.

```{toctree}
:caption: Notebooks
:hidden:

notebooks/stented_artery
notebooks/aortic_arch
```

```{toctree}
:caption: Background
:hidden:

design
```
