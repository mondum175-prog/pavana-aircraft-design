#!/usr/bin/env python
"""
run_airfoil.py -- 2D steady RANS (Spalart-Allmaras, fully turbulent) airfoil
solve at a target CL with ADflow, on a pyHyp O-mesh.  Writes one JSON result.

Normally driven through run_airfoil.sh (which activates the environment, runs
the serial "mesh" stage and then the MPI "solve" stage).  See README.md.
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

# cells around the airfoil surface / cells in the wall-normal direction, level 0
NI_FINE = 1024
NJ_FINE = 288
LEVEL_NAMES = {0: "L0 (fine)", 1: "L1 (medium)", 2: "L2 (coarse)", 3: "L3 (very coarse)"}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def to_wsl_path(p):
    """Accept C:\\... style Windows paths as well as POSIX paths."""
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
    if m:
        return "/mnt/%s/%s" % (m.group(1).lower(), m.group(2).replace("\\", "/"))
    return p


def _floats(line):
    try:
        return [float(t) for t in line.replace(",", " ").split()]
    except ValueError:
        return None


def read_coords(path):
    """Return (pts, fmt): pts is an (n,2) array ordered upper TE -> LE -> lower TE."""
    with open(path, "r", errors="replace") as f:
        raw = [ln.strip() for ln in f.readlines()]
    rows = []  # numeric rows after the header; None marks a blank line
    for ln in raw[1:]:
        if not ln:
            rows.append(None)
            continue
        v = _floats(ln)
        if v is not None and len(v) >= 2:
            rows.append(v[:2])
    while rows and rows[0] is None:
        rows.pop(0)
    first = rows[0]
    if first[0] > 1.5 and first[1] > 1.5:
        # Lednicer: counts, upper LE->TE, lower LE->TE
        fmt = "lednicer"
        nu, nl = int(round(first[0])), int(round(first[1]))
        data = np.array([r for r in rows[1:] if r is not None])
        if len(data) != nu + nl:
            raise ValueError("Lednicer counts %d+%d do not match %d points" % (nu, nl, len(data)))
        upper, lower = data[:nu], data[nu:]
        pts = np.vstack([upper[::-1], lower[1:] if np.allclose(upper[0], lower[0]) else lower])
    else:
        fmt = "selig"
        pts = np.array([r for r in rows if r is not None])
    # drop consecutive duplicates
    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) > 1e-9:
            keep.append(i)
    pts = pts[keep]
    # make the loop counter-clockwise (upper TE -> LE -> lower TE for a normal airfoil)
    x, y = pts[:, 0], pts[:, 1]
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if area < 0:
        pts = pts[::-1]
    return pts, fmt


def _side_distribution(S, n, h_le, h_te, h_max, L):
    """n cells from s=0 (LE) to s=S (TE); returns n+1 arc-length stations.
    The relative cell size is h_le at the LE, h_te at the TE and relaxes to
    h_max with length scale L in between."""
    s = np.linspace(0.0, S, 40001)
    h1 = h_le + (h_max - h_le) * (1.0 - np.exp(-s / L))
    h2 = h_te + (h_max - h_te) * (1.0 - np.exp(-(S - s) / L))
    h = np.minimum(h1, h2)
    dens = 1.0 / h
    t = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(s))])
    t *= n / t[-1]
    return np.interp(np.arange(n + 1), t, s)


def build_surface(pts, ni=NI_FINE, te_cut=None, te_open=0.0, te_blend=0.25):
    """Resample the airfoil.  Returns (loop, info); loop is closed (first == last),
    counter-clockwise, starting at the upper TE corner."""
    from scipy.interpolate import CubicSpline

    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    spl = CubicSpline(d, pts)
    dd = np.linspace(0.0, d[-1], 200001)
    P = spl(dd)
    seg = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])  # true arc length
    te_mid = 0.5 * (pts[0] + pts[-1])
    ile = int(np.argmax(np.linalg.norm(P - te_mid, axis=1)))  # LE = point farthest from the TE
    le = P[ile]
    chord = float(np.linalg.norm(te_mid - le))
    te_gap = float(np.linalg.norm(pts[0] - pts[-1]))
    blunt = te_gap > 1e-6 * chord
    te_modified = False
    end_up, end_lo = pts[0].copy(), pts[-1].copy()
    if (not blunt) and te_open and te_open > 0.0:
        # sharp TE -> open it to a thin blunt base of thickness te_open*chord while keeping the
        # chord and the camber line (same blending as XFOIL's TGAP, blending distance te_blend*chord)
        cdir = (te_mid - le) / chord
        ndir = np.array([-cdir[1], cdir[0]])
        xi = np.clip((P - le) @ cdir / chord, 0.0, 1.0)
        bl = np.exp(-np.minimum((1.0 - xi) * (1.0 / te_blend - 1.0), 15.0))
        sgn = np.where(np.arange(len(P)) <= ile, 1.0, -1.0)
        P = P + (0.5 * te_open * chord * bl * sgn)[:, None] * ndir[None, :]
        P[ile] = le
        seg = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        end_up, end_lo = P[0].copy(), P[-1].copy()
        te_gap = float(np.linalg.norm(end_up - end_lo))
        blunt = True
        te_modified = True
    elif (not blunt) and te_cut is not None and te_cut < 1.0:
        # sharp TE -> truncate at te_cut * chord (measured along the chord line) to get a thin blunt base
        cdir = (te_mid - le) / chord
        xi = (P - le) @ cdir / chord
        iu = int(np.argmax(xi[:ile] <= te_cut))  # first point (from upper TE) inside the cut
        il = ile + int(np.argmax(xi[ile:] >= te_cut))
        P = P[iu : il + 1]
        ile -= iu
        seg = seg[iu : il + 1] - seg[iu]
        end_up, end_lo = P[0].copy(), P[-1].copy()
        te_gap = float(np.linalg.norm(end_up - end_lo))
        blunt = True
        te_modified = True

    S_up = seg[ile]
    S_lo = seg[-1] - seg[ile]
    n_side = ni // 2
    kw = dict(h_le=0.22, h_te=0.25, h_max=1.7, L=0.09 * chord)
    s_up = _side_distribution(S_up, n_side, **kw)  # measured from the LE
    s_lo = _side_distribution(S_lo, n_side, **kw)
    arc = np.concatenate([S_up - s_up[::-1], S_up + s_lo[1:]])  # upper TE -> LE -> lower TE
    xy = np.column_stack([np.interp(arc, seg, P[:, 0]), np.interp(arc, seg, P[:, 1])])
    xy[0], xy[-1] = end_up, end_lo

    n_base = 0
    if blunt:
        h_te = 0.5 * (np.linalg.norm(xy[1] - xy[0]) + np.linalg.norm(xy[-1] - xy[-2]))
        n_base = int(np.clip(8 * round(te_gap / h_te / 8.0), 8, 64))
        w = np.linspace(0.0, 1.0, n_base + 1)[1:]
        base = xy[-1][None, :] + w[:, None] * (xy[0] - xy[-1])[None, :]
        loop = np.vstack([xy, base])
    else:
        xy[-1] = xy[0]
        loop = xy
    loop[-1] = loop[0]
    info = dict(
        chord=chord,
        le=[float(le[0]), float(le[1])],
        te=[float(te_mid[0]), float(te_mid[1])],
        te_thickness=te_gap,
        blunt_te=bool(blunt),
        te_cut_applied=bool(te_modified),
        n_surface_cells_fine=int(len(loop) - 1),
        n_base_cells_fine=int(n_base),
        te_spacing_fine=float(np.linalg.norm(xy[1] - xy[0])),
        le_spacing_fine=float(np.linalg.norm(xy[n_side + 1] - xy[n_side])),
    )
    return loop, info


def wall_spacing(reynolds, chord, yplus):
    """Flat-plate estimate of the wall distance for a given y+ (Re based on chord)."""
    cf = 0.026 / reynolds ** (1.0 / 7.0)
    return yplus * chord / (reynolds * np.sqrt(0.5 * cf))


# --------------------------------------------------------------------------
# stage 1: mesh (serial)
# --------------------------------------------------------------------------
def stage_mesh(a):
    from pyhyp import pyHyp
    from cgnsutilities.cgnsutilities import readGrid

    os.makedirs(a.workdir, exist_ok=True)
    pts, fmt = read_coords(a.coords)
    loop, info = build_surface(pts, te_cut=a.te_cut, te_open=a.te_open, te_blend=a.te_blend)
    chord = info["chord"]
    # fine-level first cell height: 0.35 * (y+=1 estimate), so that the
    # 2x / 4x coarsened levels have a first-cell height of y+ ~0.7 / ~1.5
    s0 = a.yplus * 0.35 * wall_spacing(a.reynolds, chord, 1.0)

    surf = os.path.join(a.workdir, "surface.fmt")
    n = len(loop)
    with open(surf, "w") as f:
        f.write("1\n%d %d %d\n" % (n, 2, 1))
        for idim in range(3):
            for j in range(2):
                for i in range(n):
                    v = loop[i, 0] if idim == 0 else (loop[i, 1] if idim == 1 else float(j))
                    f.write("%.15g\n" % v)

    opts = {
        "inputFile": surf,
        "unattachedEdgesAreSymmetry": False,
        "outerFaceBC": "farfield",
        "autoConnect": True,
        "BC": {1: {"jLow": "zSymm", "jHigh": "zSymm"}},
        "families": "wall",
        "N": NJ_FINE + 1,
        "s0": s0,
        "marchDist": a.farfield * chord,
        "ps0": -1.0,
        "pGridRatio": -1.0,
        "cMax": 3.0,
        "epsE": 1.0,
        "epsI": 2.0,
        "theta": 3.0,
        "volCoef": 0.25,
        "volBlend": 0.0001,
        "volSmoothIter": 100,
    }
    hyp = pyHyp(options=opts)
    hyp.run()
    fine = os.path.join(a.workdir, "mesh_L0.cgns")
    hyp.writeCGNS(fine)

    cells = {}
    grid = readGrid(fine)
    for lev in range(0, a.level + 1):
        if lev > 0:
            grid.coarsen()
            grid.writeToCGNS(os.path.join(a.workdir, "mesh_L%d.cgns" % lev))
        cells[lev] = int(sum((b.dims[0] - 1) * (b.dims[1] - 1) * max(b.dims[2] - 1, 1) for b in grid.blocks))
        dims = [list(map(int, b.dims)) for b in grid.blocks]
    info.update(
        coord_format=fmt,
        s0_fine=float(s0),
        farfield_chords=a.farfield,
        cells_by_level=cells,
        cells=cells[a.level],
        block_dims=dims,
        mesh_file=os.path.join(a.workdir, "mesh_L%d.cgns" % a.level),
    )
    with open(os.path.join(a.workdir, "mesh_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print("MESH OK:", json.dumps(info))


# --------------------------------------------------------------------------
# stage 2: solve (MPI)
# --------------------------------------------------------------------------
def stage_solve(a):
    from mpi4py import MPI
    from baseclasses import AeroProblem
    from adflow import ADFLOW

    comm = MPI.COMM_WORLD
    with open(os.path.join(a.workdir, "mesh_info.json")) as f:
        info = json.load(f)
    chord = info["chord"]
    le, te = np.array(info["le"]), np.array(info["te"])
    xq = le + 0.25 * (te - le)  # quarter-chord point on the chord line

    outdir = os.path.join(a.workdir, "adflow_out")
    if comm.rank == 0:
        os.makedirs(outdir, exist_ok=True)

    opts = {
        "gridFile": info["mesh_file"],
        "outputDirectory": outdir,
        "writeVolumeSolution": bool(a.write_solution),
        "writeSurfaceSolution": bool(a.write_solution),
        "writeTecplotSurfaceSolution": bool(a.write_solution),
        "monitorVariables": ["resrho", "resturb", "cl", "cd", "cmz", "yplus"],
        "surfaceVariables": ["cp", "vx", "vy", "vz", "mach", "cfx", "cfy", "yplus"],
        # physics: steady RANS, standard SA (vorticity production), no ft2 trip
        # term (= "SA-noft2", fully turbulent), freestream nu_tilde/nu = 3
        "equationType": "RANS",
        "turbulenceModel": "SA",
        "turbulenceProduction": a.sa_production,
        "turbulenceOrder": a.turb_order,
        "useft2SA": bool(a.sa_ft2),
        "useQCR": False,
        "useRotationSA": False,
        "eddyVisInfRatio": a.eddyvis_ratio,
        "liftIndex": 2,
        "infChangeCorrection": True,
        # numerics
        "discretization": a.discretization,
        "smoother": "DADI",
        "MGCycle": "sg",
        "nSubiterTurb": 10,
        "useANKSolver": True,
        "ANKSecondOrdSwitchTol": 1e-4,
        "ANKCoupledSwitchTol": 1e-6,
        "useNKSolver": True,
        "NKSwitchTol": 1e-7,
        "nCycles": a.ncycles,
        "L2Convergence": a.l2conv,
        "L2ConvergenceRel": 1e-16,
        "printTiming": False,
    }
    if a.robust:
        # for meshes where the coupled ANK stage stalls (seen on level 0): stay with the
        # segregated ANK, hand over to NK a little earlier, use stronger preconditioners
        opts.update(
            {
                "ANKCoupledSwitchTol": 1e-16,
                "NKSwitchTol": 1e-6,
                "ANKASMOverlap": 2,
                "ANKPCILUFill": 3,
                "NKASMOverlap": 2,
                "NKPCILUFill": 3,
            }
        )
    solver = ADFLOW(options=opts, comm=comm)
    ap = AeroProblem(
        name="airfoil",
        mach=a.mach,
        reynolds=a.reynolds,
        reynoldsLength=chord,
        T=a.temperature,
        alpha=a.alpha0,
        areaRef=chord * 1.0,  # mesh is one unit wide in z
        chordRef=chord,
        xRef=float(xq[0]),
        yRef=float(xq[1]),
        zRef=0.0,
        evalFuncs=["cl", "cd", "cmz", "cdp", "cdv"],
    )
    t0 = time.time()
    res = solver.solveCL(ap, a.cl, alpha0=a.alpha0, delta=0.2, tol=a.cltol, autoReset=False, maxIter=25)
    wall = time.time() - t0
    funcs = {}
    solver.evalFunctions(ap, funcs)
    it = solver.adflow.iteration
    l2 = float(np.real(it.totalrfinal) / np.real(it.totalr0))
    hist = solver.getConvergenceHistory()
    yplus_max = None
    try:
        for k in list(hist.keys()):
            if "y+" in str(k).lower() or "yplus" in str(k).lower():
                yplus_max = float(np.real(np.ravel(hist[k])[-1]))
    except Exception:
        pass
    if a.write_solution:
        solver.writeSolution(baseName="final")

    if comm.rank == 0:
        cl = float(np.real(funcs["airfoil_cl"]))
        cd = float(np.real(funcs["airfoil_cd"]))
        cmz = float(np.real(funcs["airfoil_cmz"]))
        flow_conv = bool(l2 <= a.l2conv * 1.0001) and not ap.solveFailed and not ap.fatalFail
        cl_conv = abs(cl - a.cl) <= a.cltol * 1.0001
        out = {
            "solver": "ADflow",
            "coords": a.coords,
            "mach": a.mach,
            "reynolds": a.reynolds,
            "temperature_K": a.temperature,
            "target_cl": a.cl,
            "level": a.level,
            "cl": cl,
            "cd": cd,
            "cd_counts": cd * 1e4,
            "cd_pressure": float(np.real(funcs["airfoil_cdp"])),
            "cd_viscous": float(np.real(funcs["airfoil_cdv"])),
            # ADflow's cmz is about +z (x downstream, y up), i.e. positive = nose DOWN.
            # "cm" below is the usual aeronautical convention: positive = nose UP.
            "cm": -cmz,
            "cm_convention": "about quarter chord (%.6g, %.6g), positive nose-up; equals -cmz of ADflow"
            % (xq[0], xq[1]),
            "adflow_cmz": cmz,
            "alpha_deg": float(np.real(ap.alpha)),
            "cells": info["cells"],
            "block_dims": info["block_dims"],
            "chord": chord,
            "blunt_te": info["blunt_te"],
            "te_thickness": info["te_thickness"],
            "sharp_te_was_modified": info.get("te_cut_applied", False),
            "farfield_chords": info["farfield_chords"],
            "first_cell_height_fine_level": info["s0_fine"],
            "yplus_max": yplus_max,
            "converged": bool(flow_conv and cl_conv),
            "flow_converged": flow_conv,
            "cl_converged": bool(cl_conv),
            "l2_rel_residual": l2,
            "residual_drop_orders": float(-np.log10(max(l2, 1e-300))),
            "l2_target": a.l2conv,
            "cl_solve_iterations": int(res.get("iterations", -1)) if isinstance(res, dict) else None,
            "wall_time_s": wall,
            "mpi_procs": comm.size,
            "turbulence": "SA, fully turbulent; production=%s, ft2=%s, mu_t_inf/mu=%g, turbulence advection %s"
            % (a.sa_production, bool(a.sa_ft2), a.eddyvis_ratio, a.turb_order),
            "discretization": a.discretization,
        }
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
        print("RESULT:", json.dumps(out))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("coords", help="airfoil coordinate file (Lednicer or Selig; Windows or WSL path)")
    p.add_argument("--mach", type=float, required=True)
    p.add_argument("--reynolds", type=float, required=True, help="Reynolds number based on chord")
    p.add_argument("--cl", type=float, required=True, help="target lift coefficient")
    p.add_argument("--level", type=int, default=1, choices=[0, 1, 2, 3], help="0 fine ~295k, 1 ~74k, 2 ~18k, 3 ~4.6k cells")
    p.add_argument("--out", required=True, help="JSON result file")
    p.add_argument("--workdir", default=None, help="scratch dir for mesh/solution (default: <out>.work)")
    p.add_argument("--stage", choices=["mesh", "solve"], required=True)
    p.add_argument("--alpha0", type=float, default=2.5, help="initial angle of attack guess, deg")
    p.add_argument("--farfield", type=float, default=100.0, help="farfield distance in chords")
    p.add_argument("--temperature", type=float, default=288.15, help="freestream static temperature, K")
    p.add_argument("--yplus", type=float, default=1.0, help="scale factor on the automatic wall spacing")
    p.add_argument("--l2conv", type=float, default=1e-10, help="relative total residual target")
    p.add_argument("--cltol", type=float, default=1e-5, help="tolerance on CL")
    p.add_argument("--ncycles", type=int, default=20000)
    p.add_argument(
        "--discretization",
        default="central plus scalar dissipation",
        choices=["central plus scalar dissipation", "central plus matrix dissipation", "upwind"],
    )
    p.add_argument(
        "--te-open",
        type=float,
        default=0.001,
        help="sharp TE only: open the TE to this thickness/chord, keeping chord and camber (default 0.001; 0 = keep it sharp, not recommended on this O-mesh)",
    )
    p.add_argument("--te-blend", type=float, default=0.25, help="blending distance/chord for --te-open")
    p.add_argument("--te-cut", type=float, default=None, help="sharp TE only: truncate at this x/c to make a thin blunt base")
    p.add_argument("--sa-production", default="vorticity", choices=["vorticity", "strain", "Kato-Launder"])
    p.add_argument("--sa-ft2", action="store_true", help="include the SA ft2 term (default: off = SA-noft2)")
    p.add_argument("--eddyvis-ratio", type=float, default=0.210438, help="freestream mu_t/mu (0.2104 <=> nu_tilde/nu = 3)")
    p.add_argument("--turb-order", default="first order", choices=["first order", "second order"])
    p.add_argument("--robust", action="store_true", help="more robust (slower) solver settings; use if a run stalls")
    p.add_argument("--write-solution", action="store_true", help="also write CGNS volume/surface + Tecplot surface files")
    a = p.parse_args()
    a.coords = to_wsl_path(a.coords)
    a.out = os.path.abspath(to_wsl_path(a.out))
    a.workdir = os.path.abspath(to_wsl_path(a.workdir)) if a.workdir else a.out + ".work"
    if a.stage == "mesh":
        stage_mesh(a)
    else:
        stage_solve(a)


if __name__ == "__main__":
    main()
