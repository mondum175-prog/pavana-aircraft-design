#!/bin/bash
# Usage: opt_airfoil.sh <coords> --mach M --reynolds RE --cl CL --cm-min CM --level {0,1,2,3} --out DIR
#                       [--max-iter N] [--ffd-points N] [--restart-from design_variables.json] [more options]
# Serial mesh/FFD stage, then the adjoint optimisation on NP (default 4) MPI ranks at nice 19.
# See README.md / `opt_airfoil.sh --help`.
#
# MPI_BIND (default "--bind-to none"): Open MPI otherwise pins rank i to core i, i.e. every mpirun on
# this machine piles onto the first cores (two concurrent `NP=2 run_airfoil.sh` jobs both sit on
# cores 0-1) and a 4-rank job started next to them shares those cores instead of using idle ones.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../activate.sh" >/dev/null 2>&1
NP="${NP:-4}"
MPI_BIND="${MPI_BIND---bind-to none}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case " $* " in *" --help "*|*" -h "*) exec python "$HERE/opt_airfoil.py" --help;; esac
set -e
nice -n 19 python "$HERE/opt_airfoil.py" "$@" --stage mesh
nice -n 19 mpirun $MPI_BIND -np "$NP" python "$HERE/opt_airfoil.py" "$@" --stage opt
