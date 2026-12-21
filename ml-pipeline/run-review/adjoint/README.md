# adjoint/ : gradient-based airfoil shape optimisation (MACH-Aero stack)

Extends the ADflow cross-check install in `~/pavana-xcheck` (see `../README.md`).
Nothing existing was rebuilt or upgraded; `../run_airfoil.py` / `../run_airfoil.sh`
are untouched (opt_airfoil.py imports run_airfoil.py to reuse its meshing).

    opt_airfoil.sh / opt_airfoil.py   single-point drag minimisation (this file explains it)
    install/                          the install scripts that were run + their logs
    cases/                            RAE 2822 runs (gradient check, optimisation, independent re-solves)

## Usage

    ~/pavana-xcheck/adjoint/opt_airfoil.sh <coords> --mach M --reynolds RE --cl CL --cm-min CM \
        --level {0,1,2,3} --out DIR [--max-iter N] [--ffd-points N] [--restart-from DIR0/design_variables.json]

    NP=4 (default) MPI ranks, everything at nice 19.  From PowerShell:
    wsl -d Ubuntu-24.04 -- bash -lc "~/pavana-xcheck/adjoint/opt_airfoil.sh /mnt/c/.../foil.dat --mach 0.734 --reynolds 6.5e6 --cl 0.824 --cm-min -0.092 --level 2 --out ~/pavana-xcheck/adjoint/cases/foil_L2"

Problem solved: minimise CD w.r.t. alpha and FFD control-point y-displacements, subject to
CL = target (equality, alpha is a design variable), CM >= `--cm-min` (quarter chord of the
baseline chord line, nose-up positive = minus ADflow's cmz), enclosed area >= `--area-min`
(default 1.0) x baseline and thickness >= `--thick-min` (default 0.15) x baseline at
`--thick-stations` (default 30) stations between 1 % and 99 % chord.

* Mesh, flow-solver and turbulence settings are exactly those of run_airfoil.py (pyHyp O-mesh,
  sharp TE opened to 0.1 % c, SA, JST, ANK/NK, L2 1e-10); the adjoint is ADflow's full-turbulence
  discrete adjoint (GMRES, 1e-8).
* FFD: `--ffd-points` (default 24 = 12 columns x upper/lower) control points, fitted 2 % c above/below
  the section, written to `DIR/ffd.xyz`.  Variables are pyGeo shape-function DVs that move the two
  z-planes together.  The LE column is one variable (upper and lower point move by equal and
  opposite amounts), which is the tutorial's LE/TE linear constraint built into the variable, so
  shape cannot shear-twist the section; the TE column is fixed (TE thickness kept; `--free-te-thickness`
  frees it in the same equal-and-opposite way).  24 points -> 21 shape variables + alpha.
  Bounds +-5 % c (`--dv-bound`).
* Constraints: DVConstraints `addVolumeConstraint` (one cell wide = area) and
  `addThicknessConstraints1D` along the mean line.  The volume constraint projects from a straight
  line that must lie inside the section; for RAE 2822 that line stops at 99.8 % c.
* Mesh deformation: IDWarp (`USMesh`, defaults).
* Optimiser: pyOptSparse SLSQP (default) or IPOPT (`--optimizer IPOPT`, installed, not exercised on a
  full run).  **SLSQP is run in rounds with move limits** (`--move-limit` 0.002 c initially, growing to
  `--move-limit-max` 0.006 c; `--round-iters` gradient evaluations per round, each round is a fresh
  SLSQP inside the box; the round length doubles when steps are small).  A plain single SLSQP run
  (`--move-limit 0`) overshot repeatedly on RAE 2822 (QP step to CL 0.66-0.76 / 180-244 counts, then
  the 0.1-step fallback of its line search), see cases/try1_*, cases/try2_*.
  `--max-iter` = total number of gradient evaluations.
* `--restart-from design_variables.json`: start from a previous design (same coordinates and
  `--ffd-points`; the level may differ, e.g. continue an L2 result on L1).
* `--check-grad`: adjoint vs central finite differences, then exit (see below).

Outputs in DIR:

    result.json               cl, cd, cd_counts, cm (nose-up +), alpha_deg, area_ratio (polygon area of the
                              surface-mesh loop / baseline), area_ratio_dvcon, min_thickness_ratio (+ all stations),
                              iterations, converged, stop_reason, optimizer_inform, optimality (KKT residual
                              estimate), rounds, start values, cp_start / cp_final (peak isentropic Mach, largest
                              Cp rise over 2 % c), file names
    optimized_airfoil.dat     FINAL COORDINATES, Selig (upper TE -> LE -> lower TE), the surface nodes of the
                              deformed CFD mesh in the original frame (chord stays 1: LE/TE are fixed);
                              `--normalise` rescales to LE=(0,0), chord 1
    start_airfoil.dat         same for the start-of-run surface
    design_variables.json     final alpha + shape variables (input for --restart-from);
                              design_variables_latest.json is rewritten every major iteration
    history.csv               one line per function / gradient evaluation
    opt_hist_rNNN.hst, SLSQP_rNNN.out   pyOptSparse history / SLSQP print file per round
    cp_start.dat, cp_final.dat   surface Cp and isentropic Mach (x/c, y, cp, M, is_upper)
    ffd.xyz, ffd_final.xyz, constraints.dat (Tecplot), work/ (meshes, ADflow slice files)

Limitations: chord roughly along x with the LE at the left; strongly cambered sections for which no
straight LE->TE line stays inside the section are rejected; `printIterations=False` breaks ADflow's
solveCL with this numpy, so the flow log is always verbose.

## Installation record (what was run, 2026-12-14)

Scripts: `install/02_install.sh`, `install/03_pyoptsparse.sh`, `install/04_cyipopt.sh` (logs next to them).

    source ~/pavana-xcheck/activate.sh ; cd ~/pavana-xcheck/src ; export MAKEFLAGS=-j4
    git clone --depth 1 https://github.com/mdolab/idwarp.git ; git clone --depth 1 https://github.com/mdolab/pyoptsparse.git
    git clone --depth 1 https://github.com/mdolab/multipoint.git        # pyspline, pygeo, prefoil were already cloned
    # conda-forge additions only (11 new packages, nothing existing changed)
    nice -n 19 mamba install -y -p ~/pavana-xcheck/env -c conda-forge --override-channels --freeze-installed \
        ipopt meson ninja meson-python pkg-config sqlitedict
    # pySpline 1.5.4
    cp pyspline/config/defaults/config.LINUX_GFORTRAN.mk pyspline/config/config.mk
    sed -i 's/^FF90        = gfortran/FF90        = x86_64-conda-linux-gnu-gfortran/; s/^CC       = gcc/CC       = x86_64-conda-linux-gnu-gcc/' pyspline/config/config.mk
    (cd pyspline && nice -n 19 make && pip install --no-deps --no-build-isolation .)
    # pyGeo 1.17.1 (pure python)
    (cd pygeo && pip install --no-deps --no-build-isolation .)
    # IDWarp 2.6.4 (default config works: mpifort/mpicc, PETSC_DIR, CGNS_HOME from activate.sh)
    cp idwarp/config/defaults/config.LINUX_GFORTRAN.mk idwarp/config/config.mk
    (cd idwarp && nice -n 19 make && pip install --no-deps --no-build-isolation .)
    # pyOptSparse 2.17.2 (meson build; SLSQP, CONMIN, PSQP, NSGA2, ALPSO bundled)
    pip install --no-deps "setuptools_scm>=8.2" vcs-versioning
    (cd pyoptsparse && SETUPTOOLS_SCM_PRETEND_VERSION=2.17.2 nice -n 19 pip install --no-deps --no-build-isolation -Ccompile-args=-j4 .)
    # IPOPT: pyOptSparse uses cyipopt; build it from PyPI against the conda-forge ipopt 3.13.3
    #   (ipopt.pc needs lapack.pc/blas.pc, which the env lacks -> shim .pc files in install/pc, used for this build only)
    PKG_CONFIG_PATH=~/pavana-xcheck/adjoint/install/pc:$CONDA_PREFIX/lib/pkgconfig nice -n 19 pip install --no-deps cyipopt   # 1.8.0
    # extras used by the MACH-Aero tutorial scripts (not needed by opt_airfoil.py)
    (cd multipoint && pip install --no-deps --no-build-isolation .)   # 1.4.2
    (cd prefoil    && pip install --no-deps --no-build-isolation .)   # 2.0.2

What failed: `mamba install --freeze-installed cyipopt` (unsolvable against the frozen env) and
`pip install cyipopt` without the pkg-config shims (lapack.pc not found).  SNOPT: not installed (proprietary).
ADflow was NOT rebuilt: the existing real build already contains the reverse-mode (adjoint) routines.
Commits: idwarp d399e6d (v2.6.4), pyoptsparse bf14b60, pygeo c3dc89f, pyspline 6c605ad, multipoint dc77f0e, prefoil 5360690.
`pip check` is clean; numpy is still 2.4.6.

## Gradient check (RAE 2822, M 0.734, Re 6.5e6, CL 0.824, level 2, baseline shape)

`cases/run_gradcheck.sh` -> `cases/gradcheck_L2/gradcheck.json` (flow 1e-12, adjoint 1e-11, central differences).

| variable (FFD column x/c)   | step     | dCD adjoint | dCD FD     | rel.err | dCL adjoint | dCL FD   | rel.err | dCM adjoint | dCM FD    | rel.err |
|-----------------------------|----------|-------------|------------|---------|-------------|----------|---------|-------------|-----------|---------|
| alpha [1/deg]               | 1e-3 deg | 0.0123668   | 0.0123668  | 1e-6    | 0.165596    | 0.165596 | 6e-7    | -0.00595107 | -0.00595109 | 2e-6  |
| LE column (opening)         | 1e-4     | -0.433576   | -0.433421  | 4e-4    | 3.19369     | 3.16447  | 9e-3    | 1.33206     | 1.33735   | 4e-3    |
| upper 6 (0.545, at the shock) | 1e-4   | -0.265537   | -0.265936  | 1.5e-3  | -1.0796     | -1.0915  | 1.1e-2  | -0.011457   | -0.009128 | 0.26 (abs 0.0023) |
| upper 9 (0.819)             | 1e-4     | 0.0742759   | 0.0742578  | 2e-4    | 1.87111     | 1.87390  | 1.5e-3  | -0.72892    | -0.72930  | 5e-4    |
| lower 6 (0.545)             | 1e-4     | -0.0155693  | -0.0156302 | 4e-3    | 0.696506    | 0.693811 | 4e-3    | -0.281634   | -0.281197 | 1.6e-3  |

Area (DVConstraints) derivatives agree to 1e-11.  The alpha derivatives are exact to FD accuracy.  The
shape derivatives agree to 0.02-0.5 % for CD and 0.2-1.5 % for CL/CM (the one large relative CM error is a
small number: absolute error 0.002 where typical CM derivatives are 0.3-1.3).  The differences do not go
away with the FD step (1e-3 ... 1e-6 tried, cases/gc_exact.log) and are the same with IDWarp `evalMode exact`.
A subsonic check (M 0.5, CL 0.5, cases/gc_subsonic.log) agrees 10-100x better (CL/CM 1e-5 to 8e-4, CD about
1e-3 of a very small derivative), so the transonic residual is tied to the shock (the derivative is largest
and worst at the control point under the shock).  Which side is "right" there was not established.

## RAE 2822 optimisation (M 0.734, Re 6.5e6, CL 0.824, CM >= -0.092, area >= baseline; 24 FFD points, 21 shape DVs)

Level 2 (18,576 cells), two runs because the first was stopped to change the round length:

| run                         | gradient evals | CD start -> end (counts) | CM start -> end      | alpha start -> end | area ratio | min thickness ratio |
|-----------------------------|----------------|--------------------------|----------------------|--------------------|------------|---------------------|
| cases/rae2822_opt_L2_stage1 | 38             | 196.49 -> 121.88         | -0.1071 -> -0.0920   | 2.554 -> 2.522     | 1.0000     | 1.00 -> 0.964       |
| cases/rae2822_opt_L2        | 70             | 121.88 -> 119.50         | -0.0920 -> -0.0920   | 2.522 -> 2.692     | 1.0000 (DVCon), 0.99997 (polygon) | 0.829 (at x/c 0.01) |

Not converged: both stopped at the iteration budget (108 gradient evaluations in total); the last 20
evaluations still gained about 0.5 count.  KKT residual estimate at the end: 3 % of the objective-gradient norm.
Active at the end: CL, CM (at its bound), area (at its bound).  No thickness constraint and no variable bound
is active (largest control-point move 1.1 % c, bound 5 %).

Level 1 (74,304 cells), continued from the level-2 result with `--restart-from`: the level-2 design gives
114.56 counts / CM -0.0859 / alpha 2.821 on the warped level-1 mesh; 2 + 2 + 16 gradient evaluations in three
short runs (cases/rae2822_opt_L1_stage1, _stage2, rae2822_opt_L1; the first two were stopped by hand) took it
to **112.58 counts**, CM -0.0896 (not active on this level), alpha 2.780, area ratio 1.0000 (DVCon) /
0.99996 (polygon), min thickness ratio 0.808 at x/c 0.01, max t/c 11.87 % (baseline 12.13 %).  Not converged
(iteration limit; KKT residual estimate 9 %; gains were down to 0.01 count per iteration).

Independent re-solves of the exported `optimized_airfoil.dat` with the unmodified `../run_airfoil.sh`
(new pyHyp mesh from the coordinates; `cases/resolve.sh`, results in `cases/resolve/`):

| design (optimised on) | re-solve level | CD (counts) | CM      | alpha  | optimiser's own value on that level | baseline RAE 2822 | residual drop |
|-----------------------|----------------|-------------|---------|--------|-------------------------------------|-------------------|---------------|
| level 2               | 2              | 119.25      | -0.0920 | 2.692  | 119.50 / -0.0920 / 2.692            | 196.5 / -0.1071   | 10.1 orders   |
| level 2               | 1              | 114.44      | -0.0859 | 2.820  | 114.56 / -0.0859 / 2.821 (warped L1 mesh) | 191.9 / -0.1021 | 10.2 orders |
| level 1               | 1 (`--robust`) | 112.46      | -0.0896 | 2.780  | 112.58 / -0.0896 / 2.780            | 191.9 / -0.1021   | 10.5 orders   |
| level 1               | 0 (`--robust --l2conv 4e-7 --alpha0 2.835 --cltol 5e-5 --ncycles 7000`) | 110.06 | -0.0871 | 2.829 | -   | 190.1 / -0.1004 | 6.8 orders only |

Notes on the re-solves:
* The exported coordinates reproduce the optimiser's numbers to 0.1-0.25 count, 0.0001 in CM and 0.001 deg
  in alpha on an independently generated mesh.
* Level 1 with the default solver sequence stalled in the coupled-ANK stage (resolve/optL1_L1_default_stalled.log,
  stopped by hand); `--robust` converged normally.
* Level 0 with `--robust` and the default 1e-10 target: three of the secant solves converged, the fourth
  stalled at about 7.1 orders (alpha 2.8648: CL 0.834575, CD 112.78, CM -0.0878; values steady to 8 digits; stopped by
  hand, resolve/optL1_L0_robust_l2conv1e-10_stalled.log).  The level-0 number in the table is therefore
  converged to 6.8 orders only; neighbouring, less converged secant points scatter by about +-0.5 count.
* The level-0 secant solves also show how point-designed the shape is: CL 0.72-0.77 (alpha 2.5-2.7) gives
  133-135 counts, i.e. far more drag than at the design CL of 0.824.

CPU binding: until 2026-12-15 00:20 the optimisation runs used Open MPI's default core binding and so shared
physical cores 0-1 with the `NP=2 run_airfoil.sh` jobs of the other optimiser (both were slowed).  Since then
`opt_airfoil.sh` uses `--bind-to none` and the re-solves were run with `PRTE_MCA_hwloc_default_binding_policy=none`.

How to rerun: `cases/run_gradcheck.sh`, `cases/run_opt.sh <outdir> <level> [options]`,
`cases/resolve.sh <dat> <tag> <level> [--robust]`, `cases/show_cp.py` (Cp / curvature summary).

