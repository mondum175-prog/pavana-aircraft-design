#!/bin/bash
# Usage: run_airfoil.sh <coords> --mach M --reynolds RE --cl CL --level {0,1,2,3} --out result.json [more options]
# Runs the serial mesh stage, then the ADflow solve on NP (default 4) MPI ranks at nice 19.
# See README.md / `run_airfoil.sh --help`.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/activate.sh" >/dev/null 2>&1
NP="${NP:-4}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case " $* " in *" --help "*|*" -h "*) exec python "$HERE/run_airfoil.py" --help;; esac
set -e
nice -n 19 python "$HERE/run_airfoil.py" "$@" --stage mesh
nice -n 19 mpirun -np "$NP" python "$HERE/run_airfoil.py" "$@" --stage solve
