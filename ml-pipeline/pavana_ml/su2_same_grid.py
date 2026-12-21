"""SU2 cross-check on ADflow's own grids (made by tools/adflow-xcheck/cgns_to_su2.py).

Angle of attack is held fixed in each solve and corrected between warm-started solves until lift matches.
A solve counts as converged when lift and drag have both stopped changing (Cauchy test), not at a residual level;
the residual drop is recorded so a reader can judge it.
"""
import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path

from .run_twist import utc

CONFIG = """SOLVER= RANS
KIND_TURB_MODEL= SA
MATH_PROBLEM= DIRECT
RESTART_SOL= {restart}
DISCARD_INFILES= YES
MACH_NUMBER= {mach}
AOA= {alpha:.8f}
FREESTREAM_TEMPERATURE= 288.15
REYNOLDS_NUMBER= {reynolds}
REYNOLDS_LENGTH= 1.0
REF_ORIGIN_MOMENT_X= 0.25
REF_ORIGIN_MOMENT_Y= 0.0
REF_ORIGIN_MOMENT_Z= 0.0
REF_LENGTH= 1.0
REF_AREA= 1.0
MARKER_HEATFLUX= ( AIRFOIL, 0.0 )
MARKER_FAR= ( FARFIELD )
MARKER_PLOTTING= ( AIRFOIL )
MARKER_MONITORING= ( AIRFOIL )
NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES
CFL_NUMBER= {cfl}
CFL_ADAPT= YES
CFL_ADAPT_PARAM= ( 0.5, 1.1, {cfl}, {cfl_max}, 0.01 )
ITER= {iterations}
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ERROR= 1E-2
LINEAR_SOLVER_ITER= 10
MGLEVEL= 0
CONV_NUM_METHOD_FLOW= JST
JST_SENSOR_COEFF= ( {k2}, {k4} )
TIME_DISCRE_FLOW= EULER_IMPLICIT
CONV_NUM_METHOD_TURB= SCALAR_UPWIND
MUSCL_TURB= NO
TIME_DISCRE_TURB= EULER_IMPLICIT
CFL_REDUCTION_TURB= 1.0
CONV_FIELD= ( LIFT, DRAG )
CONV_STARTITER= 500
CONV_CAUCHY_ELEMS= 200
CONV_CAUCHY_EPS= {cauchy}
MESH_FILENAME= {mesh}
MESH_FORMAT= SU2
SOLUTION_FILENAME= start_flow
RESTART_FILENAME= restart_flow
SURFACE_FILENAME= surface_flow
CONV_FILENAME= history
TABULAR_FORMAT= CSV
OUTPUT_FILES= ( RESTART, SURFACE_CSV )
OUTPUT_WRT_FREQ= 100000
SCREEN_OUTPUT= ( INNER_ITER, RMS_DENSITY, RMS_NU_TILDE, LIFT, DRAG, AVG_CFL )
SCREEN_WRT_FREQ_INNER= 50
HISTORY_OUTPUT= ( ITER, RMS_RES, AERO_COEFF, CFL_NUMBER )
"""


def solve(args, alpha, folder, start):
    folder.mkdir(parents=True, exist_ok=True)
    if start:
        target = folder / "start_flow.dat"
        target.unlink(missing_ok=True)
        os.link(start, target)
    grid = folder / "grid.su2"  # SU2 8 cannot parse a path with a drive colon
    grid.unlink(missing_ok=True)
    os.link(args.mesh, grid)
    (folder / "case.cfg").write_text(CONFIG.format(
        restart="YES" if start else "NO", mach=args.mach, alpha=alpha, reynolds=args.reynolds, cfl=args.cfl, cfl_max=args.cfl_max,
        iterations=args.iterations, k2=args.k2, k4=args.k4, cauchy=args.cauchy, mesh="grid.su2"))
    begin = time.monotonic()
    with (folder / "console.log").open("w") as log:
        code = subprocess.run([str(args.su2), "-t", str(args.threads), "case.cfg"], cwd=folder, stdout=log,
                              stderr=subprocess.STDOUT, timeout=args.timeout).returncode
    table = list(csv.reader((folder / "history.csv").open()))
    head = [name.strip().strip('"') for name in table[0]]
    data = [dict(zip(head, map(float, row))) for row in table[1:] if len(row) == len(head)]
    last, window = data[-1], data[-200:]
    text = (folder / "console.log").read_text(errors="replace")
    return {"alpha_deg": alpha, "cl": last["CL"], "cd": last["CD"], "cm_nose_up_positive": -last["CMz"], "iterations": len(data),
            "rms_density": last["rms[Rho]"], "residual_drop_orders": max(r["rms[Rho]"] for r in data[:200]) - last["rms[Rho]"],
            "cd_range_last_200": max(r["CD"] for r in window) - min(r["CD"] for r in window),
            "cl_range_last_200": max(r["CL"] for r in window) - min(r["CL"] for r in window),
            "forces_converged": code == 0 and "All convergence criteria satisfied" in text, "exit_code": code,
            "seconds": round(time.monotonic() - begin, 1), "folder": folder.name}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mesh", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--su2", type=Path, required=True)
    p.add_argument("--adflow", type=Path, help="ADflow result JSON on the same grid, for the comparison and first angle")
    p.add_argument("--mach", type=float, default=0.734)
    p.add_argument("--reynolds", type=float, default=6.5e6)
    p.add_argument("--cl", type=float, default=0.824)
    p.add_argument("--alpha0", type=float, default=2.7)
    p.add_argument("--k2", type=float, default=0.5)
    p.add_argument("--k4", type=float, default=0.02)
    p.add_argument("--cfl", type=float, default=5.0)
    p.add_argument("--cfl-max", type=float, default=100.0)
    p.add_argument("--iterations", type=int, default=20000)
    p.add_argument("--cauchy", default="1E-6")
    p.add_argument("--tolerance", type=float, default=2e-4)
    p.add_argument("--solves", type=int, default=5)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--timeout", type=int, default=6 * 3600)
    args = p.parse_args(argv)
    reference = json.loads(args.adflow.read_text()) if args.adflow else {}
    alpha, start, solves = reference.get("alpha_deg", args.alpha0), None, []
    for n in range(1, args.solves + 1):
        folder = args.out / args.name / f"solve-{n:02d}"
        solves.append(solve(args, alpha, folder, start))
        s = solves[-1]
        print(utc(), args.name, json.dumps(s), flush=True)
        if abs(s["cl"] - args.cl) <= args.tolerance or s["exit_code"]:
            break
        slope = 0.17
        if n > 1 and abs(s["alpha_deg"] - solves[-2]["alpha_deg"]) > 1e-5:
            slope = min(0.3, max(0.08, (s["cl"] - solves[-2]["cl"]) / (s["alpha_deg"] - solves[-2]["alpha_deg"])))
        alpha += max(-0.5, min(0.5, (args.cl - s["cl"]) / slope))
        start = folder / "restart_flow.dat"
    s = solves[-1]
    report = {"name": args.name, "solver": "SU2 8.6.0, SA, JST", "grid": "same nodes and cells as ADflow", "utc": utc(),
              "jst": [args.k2, args.k4], "target_cl": args.cl, "lift_matched": abs(s["cl"] - args.cl) <= args.tolerance,
              "final": s, "solves": solves,
              "adflow": {k: reference.get(k) for k in ("cd", "cm", "cl", "alpha_deg", "cells")} if reference else None}
    if reference:
        report["su2_minus_adflow_counts"] = (s["cd"] - reference["cd"]) * 1e4
    (args.out / f"{args.name}.json").write_text(json.dumps(report, indent=1))
    for pattern in ("*_flow.dat", "grid.su2"):
        for item in (args.out / args.name).rglob(pattern):
            item.unlink()


if __name__ == "__main__":
    raise SystemExit(main())