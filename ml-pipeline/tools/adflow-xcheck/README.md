# pavana-xcheck: independent RANS cross-check with ADflow

Second, independent flow solver (ADflow 2.13.1, MDO Lab, Univ. of Michigan) for
cross-checking 2D airfoil results obtained with SU2.  Everything lives in this
folder (`~/pavana-xcheck` inside the WSL2 distro `Ubuntu-24.04`); nothing was
installed system-wide and no root was used.

## Layout

    miniforge3/        Miniforge (conda) installation
    env/               conda env: python 3.11, gfortran/gcc 16.2, OpenMPI 5.0.11,
                       PETSc 3.21.6 (real), CGNS 4.5.0, numpy, scipy, mpi4py
    src/               source checkouts from github.com/mdolab (adflow, pyhyp,
                       baseclasses, cgnsutilities built; prefoil/pyspline/pygeo cloned only)
    activate.sh        `source` it to get the environment
    run_airfoil.sh     entry point (mesh + solve)
    run_airfoil.py     the actual script (stages: mesh, solve)
    cases/rae2822/     validation runs (logs, JSON results, meshes)

## Usage

From WSL:

    ~/pavana-xcheck/run_airfoil.sh <coords> --mach M --reynolds RE --cl CL --level N --out result.json [options]

From Windows PowerShell:

    wsl -d Ubuntu-24.04 -- bash -lc "~/pavana-xcheck/run_airfoil.sh /mnt/c/path/to/foil.dat --mach 0.734 --reynolds 6.5e6 --cl 0.824 --level 1 --out ~/pavana-xcheck/cases/foil_L1.json"

* `<coords>`: Lednicer (header, line with two point counts, upper LE->TE, lower
  LE->TE) or Selig (header, then upper TE -> LE -> lower TE).  Auto-detected.
  Windows paths (`C:\...`) are converted to `/mnt/c/...` automatically (quote them).
  Sharp or blunt trailing edge, auto-detected.  Chord need not be exactly 1
  (the reference chord is the LE-to-TE distance; `--reynolds` is based on it).
* `--level`: 0 = fine (~295k cells), 1 = medium (~74k), 2 = coarse (~18k),
  3 = very coarse (~4.6k).  Levels are nested (every other point of level 0).
* `--out`: JSON result file.  Scratch data (meshes, mesh_info.json, ADflow
  output) go to `<out>.work/` unless `--workdir` is given.
* The solve runs on 4 MPI ranks at `nice -n 19`; `NP=2 run_airfoil.sh ...` changes the rank count.
* Useful options: `--alpha0` (initial alpha guess, deg, default 2.5), `--farfield`
  (chords, default 100), `--temperature` (K, default 288.15), `--l2conv`
  (relative residual target, default 1e-10), `--cltol` (default 1e-5),
  `--te-open` (see below), `--write-solution` (CGNS + Tecplot surface files),
  `--discretization`, `--sa-production`, `--sa-ft2`, `--eddyvis-ratio`.
  `run_airfoil.sh --help` lists everything.

JSON keys: `cl`, `cd`, `cd_counts`, `cd_pressure`, `cd_viscous`, `cm`,
`alpha_deg`, `cells`, `converged` (flow residual target reached AND |CL-target|
<= cltol), `flow_converged`, `cl_converged`, `l2_rel_residual`,
`residual_drop_orders`, `yplus_max`, `wall_time_s`, plus the inputs and mesh facts.

`cm` is about the quarter-chord point of the chord line, **positive nose-up**
(ADflow's own `cmz` has the opposite sign; it is kept as `adflow_cmz`).
Reference area = chord x 1 (mesh is one cell, one unit, wide).

## What the script does

1. Mesh stage (serial): reads the coordinates, fits a cubic spline, redistributes
   1024 cells around the surface (clustered at LE and TE), then pyHyp marches a
   hyperbolic O-mesh with 288 cells to 100 chords.  First-cell height on level 0
   is 0.35 x (flat-plate y+ = 1 estimate), so that levels 1 and 2 are at about
   y+ 0.7 and 1.5 (cell height).  Coarser levels are made with cgnsutilities `coarsen`.
2. Solve stage (MPI): ADflow steady RANS, Spalart-Allmaras, fully turbulent,
   ANK then NK solver, secant iteration on alpha to hit the target CL.

Solver settings that matter when comparing with SU2:
* SA without the ft2 term ("SA-noft2"), vorticity-based production, freestream
  nu_tilde/nu = 3, first-order turbulence advection (ADflow default).
  On RAE 2822 switching to ADflow's own SA defaults (ft2 on, strain production)
  changed CD by 0.15 count, so this is not a sensitive choice.
* Central scheme with scalar JST dissipation (ADflow default).
* Sutherland viscosity, Pr = 0.72, T_inf = 288.15 K, characteristic farfield, no point-vortex correction.

## Sharp trailing edges: read this

An O-mesh fans out around a perfectly sharp trailing edge and resolves the near
wake very poorly.  On RAE 2822 this gave a wrong, very slowly grid-converging
answer (about 185 counts, alpha too low, CM too nose-down).  Therefore, **for a
sharp TE the script by default opens the TE to a thin blunt base of 0.1 % chord**
(`--te-open 0.001`), blending the added thickness over the last 25 % chord the
same way XFOIL's TGAP does; chord and camber line are unchanged.  The result is
insensitive to the gap size (RAE 2822, level 2: 195.5 / 196.5 / 197.3 counts for
0.05 / 0.1 / 0.2 % gap).  `--te-open 0` keeps the TE sharp (not recommended).
Coordinates that already have a blunt TE are used as they are.
`--te-cut X` is an alternative (truncate at x/c = X); it is NOT recommended for
rear-loaded sections because it changes the result a lot (RAE 2822 level 2:
196.8 / 202.2 / 209.4 counts for X = 0.998 / 0.995 / 0.99).

## If a run stalls

On the fine level (0) the default solver sequence stalled twice at about 6
orders of residual drop (coupled-ANK stage, step size -> 0).  `--robust`
(segregated ANK only, earlier NK hand-over, stronger preconditioners) fixed it;
use `--level 0 --robust`.  Check `converged` in the JSON: a run that hits
`--ncycles` without reaching the target is written with `converged: false`.
A run killed from outside writes no JSON at all.
`--discretization upwind` did not converge within 10 minutes on level 2 and was
not pursued; "central plus matrix dissipation" was also very slow.  Stay with the default.

## Validation: RAE 2822, M = 0.734, Re = 6.5e6, CL = 0.824, SA, fully turbulent

Coordinates: uiuc-rae2822.dat (sharp TE, opened to 0.1 % c by default, see above).
Farfield 100 chords, 4 MPI ranks, nice 19, 2026-12-14.  Files: `cases/rae2822/rae2822_final_L*.json`.

| level | cells   | alpha (deg) | CL       | CD (counts) | CM (c/4, nose-up +) | max y+ | residual drop | solve wall time |
|-------|---------|-------------|----------|-------------|---------------------|--------|---------------|-----------------|
| 2     | 18,576  | 2.5541      | 0.824008 | 196.50      | -0.10711            | 1.28   | 10.3 orders   | 19 s            |
| 1     | 74,304  | 2.6605      | 0.824000 | 191.90      | -0.10207            | 0.62   | 10.5 orders   | 161 s           |
| 0     | 297,216 | 2.6969      | 0.824001 | 190.06      | -0.10038            | 0.30   | 10.6 orders   | 1527 s (--robust) |

Richardson extrapolation (refinement ratio 2): CD -> 188.8 counts (observed
order 1.3), CM -> -0.0995 (order 1.6), alpha -> 2.716 deg (order 1.6).

Published values for this case are about 195 to 200 counts and CM about -0.095.
ADflow here is 3 to 5 % lower in drag (190 on the fine mesh, ~189 extrapolated)
and 0.005 more nose-down in CM.  Only level 2 (196.5) falls inside the published band.
Sensitivities measured on level 2 (they do not close the gap):
farfield 500 c instead of 100 c: -2.3 counts; second-order turbulence advection:
-0.3; ADflow default SA settings: -0.15 (measured on the sharp-TE mesh);
TE gap 0.05 / 0.1 / 0.2 %: 195.5 / 196.5 / 197.3.

With the TE kept sharp (`--te-open 0`) the O-mesh gave 185.2 (level 2) and
185.3 (level 1) counts with alpha 2.32 / 2.51 and CM -0.116 / -0.108: do not use.

Practical guidance for the cross-check: compare at level 1 (3 min per case);
expect ADflow level 1 to sit about 2 counts above its own fine-mesh value, and
treat ADflow-vs-SU2 differences below roughly 5 counts (2.5 %) as within
code-to-code scatter for this kind of transonic case.

## Installation record (what was run)

    mkdir -p ~/pavana-xcheck/dl && cd ~/pavana-xcheck/dl
    curl -fsSL -o Miniforge3.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash Miniforge3.sh -b -p ~/pavana-xcheck/miniforge3
    cd ~/pavana-xcheck
    nice -n 19 miniforge3/bin/mamba create -y -p ~/pavana-xcheck/env -c conda-forge --override-channels \
        python=3.11 numpy scipy pip setuptools make cmake swig gcc_linux-64 gxx_linux-64 gfortran_linux-64 \
        openmpi openmpi-mpifort openmpi-mpicc mpi4py "petsc=3.21=real*" petsc4py cgns
    # activate.sh: activates the env and sets PETSC_DIR=$CONDA_PREFIX, PETSC_ARCH= (empty), CGNS_HOME=$CONDA_PREFIX
    source activate.sh
    mkdir src && cd src
    for r in adflow pyhyp baseclasses cgnsutilities prefoil pyspline pygeo; do git clone --depth 1 https://github.com/mdolab/$r.git; done
    pip install ./baseclasses
    for r in cgnsutilities pyhyp adflow; do cp $r/config/defaults/config.LINUX_GFORTRAN.mk $r/config/config.mk; done
    # cgnsutilities only: its config calls plain gcc/gfortran, which do not exist in a conda env
    sed -i 's/^CC = gcc/CC = x86_64-conda-linux-gnu-gcc/; s/^FC = gfortran/FC = x86_64-conda-linux-gnu-gfortran/' cgnsutilities/config/config.mk
    (cd cgnsutilities && nice -n 19 make && pip install .)
    (cd pyhyp        && nice -n 19 make && pip install .)
    (cd adflow       && nice -n 19 make && pip install .)     # about 13 minutes with make -j 4

conda-forge has no `adflow`, `pyhyp`, `cgnsutilities`, `prefoil` or `idwarp`
packages for linux-64 (only `mdolab-baseclasses`), hence the source build.
prefoil is NOT installed (it needs pyspline, which is not on PyPI in a usable
version and was not built); run_airfoil.py does its own spline resampling and does not need it.
Commits built: adflow ecc311b (2.13.1), pyhyp 476c682, baseclasses v1.9.0, cgnsutilities v2.9.0.
