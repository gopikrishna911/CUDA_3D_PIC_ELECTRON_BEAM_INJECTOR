# CUDA_3D_PIC_ELECTRON_BEAM_INJECTOR

[![DOI](https://img.shields.io/badge/DOI-10.1088%2F1748--0221%2F21%2F12%2FT12003-blue)](https://doi.org/10.1088/1748-0221/21/12/T12003)

A GPU-accelerated three-dimensional particle-in-cell (PIC) code for high-current
electron beam transport, with the grounded cylindrical beam pipe represented
directly on a Cartesian mesh.

This is the code described in

> G. Krishna, P. Jain and A. Dhavale, *A GPU-based 3D particle-in-cell code for
> high-current electron beam dynamics*, JINST **21** (2026) T12003,
> [doi:10.1088/1748-0221/21/12/T12003](https://doi.org/10.1088/1748-0221/21/12/T12003).

## What it does

- **Field solver.** Quasi-static space charge,
  $(\nabla_\perp^2 + \gamma_0^{-2}\partial_z^2)\,\phi = -\rho/\epsilon_0$,
  on a Cartesian mesh. A Shortley–Weller boundary-adapted stencil imposes
  $\phi = 0$ on the curved pipe wall, and the system is solved by red–black
  successive over-relaxation (SOR). The relaxation factor comes from the mesh
  spectral radius rather than being tuned.
- **Particles.** Cloud-in-cell deposition and field interpolation, a Boris
  push, and the self-magnetic field $\mathbf B = \mathbf v_b \times \mathbf E / c^2$.
- **External field.** A solenoid given by an analytical fit to an on-axis
  field map, extended off axis by the paraxial expansion.
- **Boundaries.** A grounded cylindrical wall. The axial end planes are
  Dirichlet by default, with Neumann conditions as an option at either plane.
- **Benchmark mode.** Reads an ASTRA particle file, so the code can be compared
  with ASTRA on identical initial particles. It writes ASTRA-format
  `Xemit`/`Yemit`/`Zemit` files.

## Requirements

- An NVIDIA GPU and the CUDA toolkit (developed with CUDA 12.0 on an RTX A5000).
- Linux or WSL2, `make`, and `g++` with OpenMP.
- Python 3 with `numpy`, `scipy` and `matplotlib` for the analysis scripts and
  figures.

The `Makefile` builds for compute capability 8.6 (`-arch=sm_86`). For a
different GPU, change that flag, for example to `sm_89` or `sm_90`.

## Build and run

```bash
make                       # builds ./track

# ASTRA benchmark: 200 000 macroparticles from the ASTRA particle file
gunzip -k astra/bench.ini.gz && cp astra/bench.ini .
./configure.sh bench
make clean && make && ./track

# Injector case, slice-by-slice injection, macroparticle weight 1e4
./configure.sh prod 1.0e4
make clean && make && ./track
```

All run parameters are compile-time constants in `src/constants.h`. `configure.sh`
writes every parameter a mode depends on, so switching modes cannot leave a
stale setting behind. Run `./configure.sh show` to print the current settings.

| `configure.sh` mode | Purpose |
|---|---|
| `bench` | Centred ASTRA benchmark (`bench.ini`), $R = 30$ mm, $h = 1$ mm |
| `prod [weight]` | Injector case with internal slice injection |
| `pipe <R_mm>` | Benchmark bunch in a pipe of radius $R$ |
| `offset <d_mm> <on\|off>` | Displaced beam, space charge on or off |
| `grid <dx_mm>` | Mesh-spacing study |

Other switches in `src/constants.h`:

| Switch | Meaning |
|---|---|
| `LSC_QS` | 1: quasi-static field equation (default). 0: static Poisson equation |
| `Z_NEUMANN` | End planes. 0: both Dirichlet. 1: both Neumann. 2: exit Neumann. 3: entrance Neumann |
| `FIXED_SEED` | Non-zero: fixed injection seed, for paired runs |
| `SPACE_CHARGE` | 0 skips the field solve (external field only) |
| `BEAM_SELF_B` | Include the self-magnetic field |
| `USE_SOR`, `SOR_OMEGA` | Red–black SOR; `SOR_OMEGA 0.0` uses the predicted optimum |

## Output

| File | Content |
|---|---|
| `cuda.Xemit.001`, `cuda.Yemit.001`, `cuda.Zemit.001` | Benchmark statistics along $z$, in ASTRA column order |
| `prod.Xemit.001`, `prod.Yemit.001`, `prod.Zemit.001` | The same for the injector case |
| `particles_t9999_test2.csv` | Particles recorded as they cross the exit plane |
| `bunch_snapshot.csv` | Full bunch at a fixed time, for the slice analysis |

`analysis/analyze_exit.py` turns the exit-plane file into beam sizes,
emittances, Twiss parameters and slice energies, and plots the phase space.
`analysis/compare_astra.py` and `analysis/compare_energy.py` compare a run with
ASTRA.

## Validation

The standalone tests in `tests/` need no GPU.

| Test | Checks | Build |
|---|---|---|
| `tests/poisson3d.cpp` | 3D solver against the analytic potential of a uniform beam; Dirichlet/Neumann end planes | `g++ -O2 -std=c++17 tests/poisson3d.cpp -o poisson3d` |
| `tests/poisson2d.cpp` | 2D reduction for the finest mesh | `g++ -O2 -std=c++17 tests/poisson2d.cpp -o poisson2d` |
| `tests/test_poisson.cpp` | Original solver test of the submitted manuscript | `g++ -O2 -std=c++17 tests/test_poisson.cpp -o test_poisson` |
| `tests/test_image.cpp` | Image field of a displaced beam in the grounded pipe | `g++ -O2 -std=c++17 tests/test_image.cpp -o test_image` |
| `tests/test_pusher.cpp` | Boris integrator against closed-form solutions | `make test_pusher` |
| `tests/solenoid_scan.cpp` | Solenoid field model against the field map | `make solenoid_scan` |

Example: the cloud-in-cell convergence point at $h = 0.5$ mm with the
quasi-static operator.

```bash
QS=1 ./poisson3d 0.5 -201 201 D cic
```

`analysis/screen_evolving.py` evaluates the exact quasi-static field of a
uniform cylinder in a grounded pipe along the simulated envelope. This is the
analytic model compared with the pipe-radius scan in the paper.

## Reproducing the paper

- `scripts/` holds the run scripts used for the revised manuscript:
  quasi-static reruns, end-plane tests, the pipe-radius scan and the
  displaced-beam wall test. Each script configures, builds and runs a series of
  cases, then writes its results to `results_v2/`.
- `figures/revised_figures.ipynb` regenerates every figure of the paper from
  those outputs.
- `bench/poisson_bench.cu` is the CPU-versus-GPU scaling study of the field
  solver, built with `make poisson_bench`.
- `astra/` contains the ASTRA benchmark input (`bench.in`), the particle file
  (`bench.ini.gz`) and the ASTRA output used for the comparison. ASTRA itself is
  not included; it is available from DESY.

## Repository layout

```
├── Makefile, configure.sh
├── src/         simulation code: main.cu, distribute.cu, integrator.cu, poisson.cu,
│                fields.cu, particles.cu, simulation.cuh, constants.h, solenoid_table.h
├── tests/       standalone validation programs
├── bench/       field-solver scaling study
├── analysis/    post-processing and comparison with ASTRA
├── scripts/     run series for the paper
├── figures/     figure notebook
└── astra/       ASTRA benchmark inputs and reference output
```

## Citation

If you use this code, please cite the paper:

```bibtex
@article{Krishna2026,
  author  = {Krishna, Gopi and Jain, Puneet and Dhavale, Asavari},
  title   = {A {GPU}-based {3D} particle-in-cell code for high-current electron beam dynamics},
  journal = {Journal of Instrumentation},
  volume  = {21},
  number  = {12},
  pages   = {T12003},
  year    = {2026},
  doi     = {10.1088/1748-0221/21/12/T12003}
}
```

GitHub's "Cite this repository" button reads the same reference from
`CITATION.cff`.

## License

MIT; see `LICENSE`.
