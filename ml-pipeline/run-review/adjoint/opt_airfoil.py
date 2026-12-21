#!/usr/bin/env python
"""
opt_airfoil.py -- single-point, gradient-based (adjoint) drag minimisation of an
airfoil with the MACH-Aero stack: pyHyp mesh (same as ../run_airfoil.py), pyGeo
FFD (DVGeometry) + DVConstraints, IDWarp mesh deformation, ADflow RANS-SA flow
and adjoint, pyOptSparse SLSQP (or IPOPT).

    minimise    CD
    w.r.t.      alpha, FFD control-point y displacements
    subject to  CL  = target
                CM >= cm_min          (quarter chord, nose-up positive = -cmz of ADflow)
                area      >= area_min  * baseline   (DVConstraints volume constraint)
                thickness >= thick_min * baseline   at N chordwise stations

Normally driven through opt_airfoil.sh (serial "mesh" stage, then MPI "opt" stage).
See README.md in this directory.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import run_airfoil as ra  # noqa: E402  (meshing + solver settings are reused, the file is not modified)

GAMMA = 1.4


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def polygon_area(xy):
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def split_surfaces(loop_air):
    """loop_air: upper TE -> LE -> lower TE.  Returns (upper, lower), both with increasing x."""
    imin = int(np.argmin(loop_air[:, 0]))
    up = loop_air[: imin + 1][::-1]
    lo = loop_air[imin:]

    def mono(p):
        keep = [0]
        for i in range(1, len(p)):
            if p[i, 0] > p[keep[-1], 0] + 1e-12:
                keep.append(i)
        return p[keep]

    return mono(up), mono(lo)


def write_selig(path, xy, title):
    with open(path, "w") as f:
        f.write(title + "\n")
        for x, y in xy:
            f.write("%.9f %.9f\n" % (x, y))


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        return float(np.real(o))
    if isinstance(o, complex):
        return float(o.real)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def read_slice_file(path):
    """Parse the first zone of an ADflow Tecplot slice file. Returns dict name -> array."""
    import re

    with open(path) as f:
        lines = f.readlines()
    names, n, data, i = None, None, [], 0
    while i < len(lines):
        ln = lines[i].strip()
        low = ln.lower()
        if low.startswith("variables"):
            names = re.findall(r'"([^"]+)"', ln)
        elif low.startswith("zone") or "nodes" in low:
            m = re.search(r"nodes\s*=\s*(\d+)", low)
            if m:
                n = int(m.group(1))
        elif n is not None and names is not None and ln and (ln[0].isdigit() or ln[0] in "-+."):
            for k in range(n):
                data.append([float(t) for t in lines[i + k].split()])
            break
        i += 1
    arr = np.array(data)
    return {nm: arr[:, k] for k, nm in enumerate(names)}


def cp_analysis(slice_file, mach, xle, chord, out_file=None):
    """Surface Cp from the slice file -> isentropic Mach and a simple shock indicator."""
    d = read_slice_file(slice_file)
    x, y, cp = d["CoordinateX"], d["CoordinateY"], d["CoefPressure"]
    pr = 1.0 + 0.5 * GAMMA * mach**2 * cp  # p / p_inf
    p0 = (1.0 + 0.2 * mach**2) ** 3.5
    mis = np.sqrt(np.maximum(((p0 / np.maximum(pr, 1e-6)) ** (2.0 / 7.0) - 1.0) * 5.0, 0.0))
    xc = (x - xle) / chord
    # upper surface: above the local mid line
    order = np.argsort(xc)
    xs = np.linspace(0.0, 1.0, 201)
    ymid = np.interp(xs, xc[order], y[order])  # crude (mixes both surfaces) but adequate as a divider after smoothing
    ymid = np.convolve(np.pad(ymid, 10, mode="edge"), np.ones(21) / 21.0, mode="valid")
    upper = y > np.interp(xc, xs, ymid)
    res = {}
    for nm, msk in (("upper", upper), ("lower", ~upper)):
        o = np.argsort(xc[msk])
        xx, cc, mm = xc[msk][o], cp[msk][o], mis[msk][o]
        sel = (xx > 0.05) & (xx < 0.95)
        xg = np.linspace(0.05, 0.95, 451)
        cg = np.interp(xg, xx, cc)
        w = 10  # 0.02 c window
        jump = cg[w:] - cg[:-w]
        k = int(np.argmax(jump))
        res[nm] = {
            "max_isentropic_mach": float(mm[sel].max()),
            "x_of_max_mach": float(xx[sel][int(np.argmax(mm[sel]))]),
            "max_cp_rise_over_0.02c": float(jump[k]),
            "x_of_max_cp_rise": float(xg[k] + 0.01),
        }
    if out_file:
        o = np.argsort(np.where(upper, -xc, xc + 10.0))
        np.savetxt(
            out_file,
            np.column_stack([xc, y, cp, mis, upper.astype(float)])[o],
            header="x/c  y  cp  isentropic_mach  is_upper",
            fmt="%.7f",
        )
    return res


# --------------------------------------------------------------------------
# stage 1: mesh + FFD (serial)
# --------------------------------------------------------------------------
def stage_mesh(a):
    os.makedirs(a.out, exist_ok=True)
    ns = argparse.Namespace(
        coords=a.coords,
        workdir=a.workdir,
        te_cut=None,
        te_open=a.te_open,
        te_blend=a.te_blend,
        yplus=1.0,
        reynolds=a.reynolds,
        farfield=a.farfield,
        level=a.level,
    )
    ra.stage_mesh(ns)  # writes mesh_L*.cgns and mesh_info.json into the workdir (identical to run_airfoil.py)

    pts, _ = ra.read_coords(a.coords)
    loop, info = ra.build_surface(pts, te_cut=None, te_open=a.te_open, te_blend=a.te_blend)
    chord = info["chord"]
    step = 2**a.level
    loop_lev = loop[:-1][::step]  # closed loop without the repeated last point, at mesh-level resolution
    n_air = ra.NI_FINE // step + 1  # upper TE ... LE ... lower TE (the rest are TE-base points)
    up, lo = split_surfaces(loop[: ra.NI_FINE + 1])
    xmin, xmax = float(loop[:, 0].min()), float(loop[:, 0].max())

    def yu(x):
        return np.interp(np.clip(x, xmin, xmax), up[:, 0], up[:, 1])

    def yl(x):
        return np.interp(np.clip(x, xmin, xmax), lo[:, 0], lo[:, 1])

    # ---- FFD box: nx columns x 2 (lower/upper) x 2 (z = 0, 1), fitted to the airfoil
    nx = a.ffd_points // 2
    if nx < 4:
        raise ValueError("--ffd-points must be at least 8")
    xs = np.linspace(xmin - a.ffd_xmargin * chord, xmax + a.ffd_xmargin * chord, nx)
    ffd = np.zeros((nx, 2, 2, 3))
    for k in range(2):
        ffd[:, 0, k, 0] = xs
        ffd[:, 1, k, 0] = xs
        ffd[:, 0, k, 1] = yl(xs) - a.ffd_ymargin * chord
        ffd[:, 1, k, 1] = yu(xs) + a.ffd_ymargin * chord
        ffd[:, :, k, 2] = float(k)
    ffd_file = os.path.join(a.out, "ffd.xyz")
    with open(ffd_file, "w") as f:
        f.write("1\n%d 2 2\n" % nx)
        for ell in range(3):
            for k in range(2):
                for j in range(2):
                    for i in range(nx):
                        f.write("%.15f " % ffd[i, j, k, ell])
                    f.write("\n")

    # ---- thickness stations (on the mean line) and the area ("volume") constraint lines
    xt = xmin + chord * np.linspace(a.thick_x0, a.thick_x1, a.thick_stations)
    thk_pts = [[float(x), float(0.5 * (yu(x) + yl(x))), 0.5] for x in xt]
    # The DVConstraints volume constraint projects from a straight LE->TE line, which must lie inside
    # the section.  Aft-cambered sections (RAE 2822) need a slightly tilted line and sometimes a
    # larger TE margin: search for the line with the largest clearance.
    inside, used_margin = False, None
    for mte in [a.area_margin, 0.002, 0.005, 0.01, 0.02, 0.05]:
        if mte < a.area_margin:
            continue
        xa0, xa1 = xmin + a.area_margin * chord, xmax - mte * chord
        xx = np.linspace(xa0, xa1, 2000)
        yuu, yll = yu(xx), yl(xx)
        best = (-1.0, None, None)
        for f0 in np.linspace(0.05, 0.95, 19):
            for f1 in np.linspace(0.05, 0.95, 19):
                y0 = yll[0] + f0 * (yuu[0] - yll[0])
                y1 = yll[-1] + f1 * (yuu[-1] - yll[-1])
                yline = y0 + (y1 - y0) * (xx - xa0) / (xa1 - xa0)
                clr = float(np.min(np.minimum(yuu - yline, yline - yll) / (yuu - yll)))
                if clr > best[0]:
                    best = (clr, y0, y1)
        if best[0] > 0.02:
            inside, used_margin = True, mte
            pa0, pa1 = [float(xa0), float(best[1])], [float(xa1), float(best[2])]
            print("area constraint line: (%.5f, %.6f) -> (%.5f, %.6f), TE margin %.4f c, min relative clearance %.3f"
                  % (pa0[0], pa0[1], pa1[0], pa1[1], mte, best[0]))
            break
    if not inside:
        raise RuntimeError(
            "The straight line used for the DVConstraints area constraint leaves the airfoil "
            "(strongly cambered section?). Not supported by this script."
        )
    setup = dict(
        ffd_file=ffd_file,
        ffd_nx=nx,
        thk_pts=thk_pts,
        area_le=pa0,
        area_te=pa1,
        area_te_margin=used_margin,
        loop_level=loop_lev.tolist(),
        n_airfoil_points=n_air,
        baseline_polygon_area=polygon_area(loop_lev),
        baseline_thickness_at_stations=[float(yu(x) - yl(x)) for x in xt],
        xmin=xmin,
        xmax=xmax,
    )
    with open(os.path.join(a.workdir, "opt_setup.json"), "w") as f:
        json.dump(setup, f)
    print("OPT SETUP OK: ffd %dx2x2 -> %s, %d thickness stations" % (nx, ffd_file, len(thk_pts)))


# --------------------------------------------------------------------------
# stage 2: optimisation / gradient check (MPI)
# --------------------------------------------------------------------------
def stage_opt(a):
    from mpi4py import MPI
    from baseclasses import AeroProblem
    from adflow import ADFLOW
    from idwarp import USMesh
    from pygeo import DVGeometry, DVConstraints
    from pyoptsparse import Optimization, OPT

    comm = MPI.COMM_WORLD
    root = comm.rank == 0
    t_start = time.time()
    with open(os.path.join(a.workdir, "mesh_info.json")) as f:
        info = json.load(f)
    with open(os.path.join(a.workdir, "opt_setup.json")) as f:
        setup = json.load(f)
    chord = info["chord"]
    le, te = np.array(info["le"]), np.array(info["te"])
    xq = le + 0.25 * (te - le)
    outdir = os.path.join(a.workdir, "adflow_out")
    if root:
        os.makedirs(outdir, exist_ok=True)

    # ---------------- flow solver: same options as run_airfoil.py + adjoint options
    opts = {
        "gridFile": info["mesh_file"],
        "outputDirectory": outdir,
        "writeVolumeSolution": False,
        "writeSurfaceSolution": False,
        "writeTecplotSurfaceSolution": False,
        "monitorVariables": ["resrho", "resturb", "cl", "cd", "cmz", "yplus"],
        "surfaceVariables": ["cp", "vx", "vy", "vz", "mach", "cfx", "cfy", "yplus"],
        "equationType": "RANS",
        "turbulenceModel": "SA",
        "turbulenceProduction": "vorticity",
        "turbulenceOrder": "first order",
        "useft2SA": False,
        "useQCR": False,
        "useRotationSA": False,
        "eddyVisInfRatio": 0.210438,
        "liftIndex": 2,
        "infChangeCorrection": True,
        "discretization": "central plus scalar dissipation",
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
        # adjoint
        "adjointSolver": "GMRES",
        "adjointL2Convergence": a.adjoint_l2conv,
        "ADPC": True,
        "adjointMaxIter": 2000,
        "adjointSubspaceSize": 300,
        "ILUFill": 2,
        "ASMOverlap": 1,
        "outerPreconIts": 3,
        "frozenTurbulence": False,
        "setMonitor": False,
    }
    if a.robust:
        opts.update(
            {
                "ANKCoupledSwitchTol": 1e-16,
                "NKSwitchTol": 1e-6,
                "ANKASMOverlap": 2,
                "ANKPCILUFill": 3,
                "NKASMOverlap": 2,
                "NKPCILUFill": 3,
                "ILUFill": 3,
                "ASMOverlap": 2,
            }
        )
    if a.adflow_json:
        opts.update(json.loads(a.adflow_json))
    solver = ADFLOW(options=opts, comm=comm)
    solver.addSlices("z", [0.5], sliceType="absolute")
    ap = AeroProblem(
        name="airfoil",
        mach=a.mach,
        reynolds=a.reynolds,
        reynoldsLength=chord,
        T=a.temperature,
        alpha=a.alpha0,
        areaRef=chord * 1.0,
        chordRef=chord,
        xRef=float(xq[0]),
        yRef=float(xq[1]),
        zRef=0.0,
        evalFuncs=["cl", "cd", "cmz"],
    )

    # ---------------- geometry: FFD, shape-function DVs
    DVGeo = DVGeometry(setup["ffd_file"])
    lidx = DVGeo.getLocalIndex(0)  # (nx, 2, 2): chordwise, lower/upper, z
    nx = lidx.shape[0]
    up_dir = np.array([0.0, 1.0, 0.0])
    shapes, labels = [], []
    # leading-edge column: upper and lower control points move by equal and opposite amounts
    # (= the tutorial's LE/TE linear constraint, built into the variable -> no shearing twist)
    shapes.append({lidx[0, 1, 0]: up_dir, lidx[0, 1, 1]: up_dir, lidx[0, 0, 0]: -up_dir, lidx[0, 0, 1]: -up_dir})
    labels.append("le_open")
    for i in range(1, nx - 1):
        shapes.append({lidx[i, 1, 0]: up_dir, lidx[i, 1, 1]: up_dir})
        labels.append("upper_%d" % i)
    for i in range(1, nx - 1):
        shapes.append({lidx[i, 0, 0]: up_dir, lidx[i, 0, 1]: up_dir})
        labels.append("lower_%d" % i)
    if a.free_te_thickness:
        shapes.append(
            {lidx[-1, 1, 0]: up_dir, lidx[-1, 1, 1]: up_dir, lidx[-1, 0, 0]: -up_dir, lidx[-1, 0, 1]: -up_dir}
        )
        labels.append("te_open")
    ndv = len(shapes)
    bnd = a.dv_bound * chord
    DVGeo.addShapeFunctionDV(
        "shape", shapes, lower=-bnd * np.ones(ndv), upper=bnd * np.ones(ndv), scale=a.shape_scale / chord
    )
    solver.setDVGeo(DVGeo)
    mesh_opts = {"gridFile": info["mesh_file"], "evalMode": a.warp_evalmode}
    if a.warp_json:
        mesh_opts.update(json.loads(a.warp_json))
    mesh = USMesh(options=mesh_opts, comm=comm)
    solver.setMesh(mesh)

    # ---------------- geometric constraints (on the baseline surface)
    DVCon = DVConstraints()
    DVCon.setDVGeo(DVGeo)
    DVCon.setSurface(solver.getTriangulatedMeshSurface())
    eps = 1e-4
    p0, p1 = setup["area_le"], setup["area_te"]
    le_list = [[p0[0], p0[1], eps], [p0[0], p0[1], 1.0 - eps]]
    te_list = [[p1[0], p1[1], eps], [p1[0], p1[1], 1.0 - eps]]
    DVCon.addVolumeConstraint(
        le_list, te_list, 2, a.area_stations, lower=a.area_min, upper=3.0, scaled=True, scale=a.area_con_scale, name="area"
    )
    nthk = len(setup["thk_pts"])
    DVCon.addThicknessConstraints1D(
        setup["thk_pts"], nthk, [0.0, 1.0, 0.0], lower=a.thick_min, upper=3.0, scaled=True, name="thk"
    )
    if root:
        DVCon.writeTecplot(os.path.join(a.out, "constraints.dat"))

    # ---------------- ordered surface points (for the coordinate export)
    loop0 = np.array(setup["loop_level"])
    n_air = setup["n_airfoil_points"]

    def gather_surface():
        p = solver.getSurfaceCoordinates(solver.allWallsGroup)
        allp = comm.gather(np.real(p), root=0)
        if root:
            return np.vstack([q for q in allp if len(q)])
        return None

    perm = None
    P0 = gather_surface()
    if root:
        from scipy.spatial import cKDTree

        z0 = np.where(np.abs(P0[:, 2]) < 1e-6)[0]
        tree = cKDTree(P0[z0, :2])
        dist, j = tree.query(loop0)
        perm = z0[j]
        print("surface ordering: %d loop points matched, max mismatch %.3e" % (len(loop0), dist.max()), flush=True)
        if dist.max() > 1e-7 * chord:
            raise RuntimeError("could not match the mesh surface to the baseline loop (%.3e)" % dist.max())
    area0_poly = setup["baseline_polygon_area"]

    def current_loop():
        P = gather_surface()
        return P[perm, :2] if root else None

    # ---------------- restart / initial design
    x_shape0 = np.zeros(ndv)
    alpha_init = a.alpha0
    if a.restart_from:
        with open(a.restart_from) as f:
            rs = json.load(f)
        x_shape0 = np.array(rs["shape"], dtype=float)
        if len(x_shape0) != ndv:
            raise ValueError("restart file has %d shape variables, this setup has %d" % (len(x_shape0), ndv))
        alpha_init = float(np.ravel(rs["alpha_airfoil"])[0])
        DVGeo.setDesignVars({"shape": x_shape0})

    # CL-matched starting point (secant on alpha, as in run_airfoil.py)
    solver.solveCL(ap, a.cl, alpha0=alpha_init, delta=0.2, tol=1e-5, autoReset=False, maxIter=25)
    alpha_start = float(np.real(ap.alpha))
    ap.addDV("alpha", value=alpha_start, lower=alpha_start - 6.0, upper=alpha_start + 6.0, scale=a.alpha_scale)
    aname = "alpha_" + ap.name

    # ---------------- optional extra lift points (multi-point): each is trimmed to its own CL at every
    # evaluation, and the objective becomes the mean drag over all points. CL and CM constraints stay on
    # the main point only.
    extras = []
    for k, clk in enumerate(float(s) for s in a.extra_cl.split(",") if s.strip()):
        apk = AeroProblem(
            name="mp%d" % k, mach=a.mach, reynolds=a.reynolds, reynoldsLength=chord, T=a.temperature,
            alpha=alpha_start + (clk - a.cl) / 0.17, areaRef=chord * 1.0, chordRef=chord,
            xRef=float(xq[0]), yRef=float(xq[1]), zRef=0.0, evalFuncs=["cl", "cd"],
        )
        apk.addDV("alpha", value=float(np.real(apk.alpha)), lower=-10.0, upper=14.0, scale=1.0)
        extras.append({"ap": apk, "cl": clk})
    nmp = 1 + len(extras)

    hist_rows = []
    state = {"neval": 0, "nsens": 0, "last_good": None, "best": None, "cd_start": None, "round_pts": []}
    hist_file = os.path.join(a.out, "history.csv")
    if root:
        with open(hist_file, "w") as f:
            f.write("eval,kind,major_iter,cd_counts,cl,cm,alpha_deg,area_ratio_dvcon,min_thickness_ratio,fail,wall_s\n")

    def log(kind, r):
        if not root:
            return
        row = "%d,%s,%d,%.6f,%.8f,%.8f,%.6f,%.8f,%.6f,%d,%.1f" % (
            state["neval"],
            kind,
            max(state["nsens"] - 1, 0),
            r["cd"] * 1e4,
            r["cl"],
            r["cm"],
            r["alpha"],
            r["area"],
            r["thk_min"],
            int(r["fail"]),
            time.time() - t_start,
        )
        hist_rows.append(row)
        with open(hist_file, "a") as f:
            f.write(row + "\n")
        print("HIST " + row, flush=True)

    def evaluate(x, extra=False):
        """Flow solve at design x. Returns a plain result dict (same on all ranks)."""
        DVGeo.setDesignVars(x)
        # plain float: with numpy 2 a 1-element array breaks ADflow's "%f" printing of alpha
        ap.setDesignVars({aname: float(np.ravel(x[aname])[0])})
        funcs = {}
        DVCon.evalFunctions(funcs)
        mp_cd, mp_fail = [], False
        for e in extras:  # solved before the main point so the solver is left on the main point
            try:
                # Off-design points can stall in residual with steady forces, so they get an iteration cap
                # and are accepted on lift match alone (their residual is not required to reach L2Convergence).
                if a.extra_ncycles:
                    solver.setOption("nCycles", a.extra_ncycles)
                solver.solveCL(e["ap"], e["cl"], alpha0=float(np.real(e["ap"].alpha)), delta=0.1, tol=1e-4,
                               autoReset=False, maxIter=8)
                fk = {}
                solver.evalFunctions(e["ap"], fk, evalFuncs=["cl", "cd"])
                clk = float(np.real(fk[e["ap"].name + "_cl"]))
                mp_cd.append(float(np.real(fk[e["ap"].name + "_cd"])))
                if abs(clk - e["cl"]) > 3e-4 or not np.isfinite(mp_cd[-1]):
                    mp_fail = True
            except Exception as err:  # a failed trim counts as a failed evaluation
                if root:
                    print("MP point failed: %r" % (err,), flush=True)
                mp_cd.append(float("nan"))
                mp_fail = True
            finally:
                solver.setOption("nCycles", a.ncycles)
        solver(ap, writeSolution=False)
        ef = ["cl", "cd", "cmz"] + (["cdp", "cdv"] if extra else [])
        solver.evalFunctions(ap, funcs, evalFuncs=ef)
        solver.checkSolutionFailure(ap, funcs)
        fail = bool(funcs.get("fail", False))
        r = {
            "cl": float(np.real(funcs["airfoil_cl"])),
            "cd": float(np.real(funcs["airfoil_cd"])),
            "cm": -float(np.real(funcs["airfoil_cmz"])),
            "alpha": float(np.real(ap.alpha)),
            "area": float(np.real(np.ravel(funcs["area"])[0])),
            "thk": np.real(np.ravel(funcs["thk"])).copy(),
            "fail": fail,
        }
        r["thk_min"] = float(r["thk"].min())
        if extra:
            r["cdp"] = float(np.real(funcs["airfoil_cdp"]))
            r["cdv"] = float(np.real(funcs["airfoil_cdv"]))
        if extras:
            r["cd_main"] = r["cd"]
            r["cd_points"] = [r["cd"]] + mp_cd
            r["cd"] = float(np.mean(r["cd_points"]))
            r["fail"] = r["fail"] or mp_fail
            if root:
                print("MP cd counts at CL %s: %s -> mean %.4f" % (
                    [a.cl] + [e["cl"] for e in extras], ["%.4f" % (c * 1e4) for c in r["cd_points"]], r["cd"] * 1e4), flush=True)
        if not all(np.isfinite([r["cl"], r["cd"], r["cm"]])):
            r["fail"] = True
        return r

    def gradients():
        """Adjoint total derivatives at the current state: dict func -> dict dv -> array."""
        fs = {}
        DVCon.evalFunctionsSens(fs)
        solver.evalFunctionsSens(ap, fs, evalFuncs=["cl", "cd", "cmz"])
        solver.checkAdjointFailure(ap, fs)
        g = {
            "cd": {k: np.real(np.atleast_1d(v)).ravel() for k, v in fs["airfoil_cd"].items()},
            "cl": {k: np.real(np.atleast_1d(v)).ravel() for k, v in fs["airfoil_cl"].items()},
            "cm": {k: -np.real(np.atleast_1d(v)).ravel() for k, v in fs["airfoil_cmz"].items()},
            "area": {"shape": np.real(np.atleast_2d(fs["area"]["shape"]))},
            "thk": {"shape": np.real(np.atleast_2d(fs["thk"]["shape"]))},
            "fail": bool(fs.get("fail", False)),
        }
        if extras:
            g["cd"] = {k: v / nmp for k, v in g["cd"].items()}
            for e in extras:
                # drag gradient at constant lift: d(cd)/dx - (dcd/dalpha)/(dcl/dalpha) * d(cl)/dx
                fk, nm = {}, e["ap"].name
                solver.evalFunctionsSens(e["ap"], fk, evalFuncs=["cl", "cd"])
                ak = "alpha_" + nm
                cd_a = float(np.real(np.ravel(fk[nm + "_cd"][ak])[0]))
                cl_a = float(np.real(np.ravel(fk[nm + "_cl"][ak])[0]))
                red = np.real(np.atleast_1d(fk[nm + "_cd"]["shape"])).ravel() - (cd_a / cl_a) * np.real(
                    np.atleast_1d(fk[nm + "_cl"]["shape"])).ravel()
                g["cd"]["shape"] = g["cd"]["shape"] + red / nmp
        return g

    x0 = {aname: np.array([alpha_start]), "shape": x_shape0.copy()}
    r0 = evaluate(x0, extra=True)
    state["cd_start"] = r0["cd"]
    log("start", r0)
    solver.writeSolution(baseName="start")
    loop_start = current_loop()

    def post_cp(base):
        if not root:
            return None
        try:
            import glob

            fl = sorted(glob.glob(os.path.join(outdir, base + "*slices*.dat")))
            return cp_analysis(fl[-1], a.mach, float(le[0]), chord, os.path.join(a.out, "cp_%s.dat" % base))
        except Exception as e:  # diagnostics only
            return {"error": repr(e)}

    cp_start = post_cp("start")

    # ======================================================================
    # gradient check mode
    # ======================================================================
    if a.check_grad:
        g = gradients()
        tests = [(aname, 0, "alpha [1/deg]")]
        ks = a.check_dvs if a.check_dvs else [1 + (nx - 2) // 2, nx - 3, nx - 1 + (nx - 2) // 2, 0]
        for k in ks:
            tests.append(("shape", int(k), "shape[%d] %s [1/length]" % (k, labels[k])))
        rows = []
        for dv, k, lab in tests:
            for h in a.fd_steps:
                hh = h if dv == "shape" else h * 10.0  # alpha step in deg is 10x the shape step
                vals = []
                for sgn in (+1.0, -1.0):
                    x = {aname: x0[aname].copy(), "shape": x0["shape"].copy()}
                    x[dv][k] += sgn * hh
                    vals.append(evaluate(x))
                row = {"dv": lab, "step": hh}
                for fn in ("cd", "cl", "cm", "area"):
                    fd = (vals[0][fn] - vals[1][fn]) / (2 * hh)
                    if fn == "area":
                        ad = 0.0 if dv != "shape" else float(g["area"]["shape"][0, k])
                    else:
                        ad = float(g[fn][dv][k])
                    row[fn] = {"adjoint": ad, "fd": fd, "rel_err": abs(ad - fd) / max(abs(fd), 1e-30)}
                rows.append(row)
                if root:
                    print("GRADCHECK", json.dumps(row), flush=True)
        if root:
            with open(os.path.join(a.out, "gradcheck.json"), "w") as f:
                json.dump(jsonable({"baseline": {k: v for k, v in r0.items() if k != "thk"}, "rows": rows,
                                    "l2conv": a.l2conv, "adjoint_l2conv": a.adjoint_l2conv, "level": a.level,
                                    "labels": labels}), f, indent=1)
            print("\n%-34s %-9s %-5s %14s %14s %10s" % ("variable", "step", "func", "adjoint", "central FD", "rel.err"))
            for row in rows:
                for fn in ("cd", "cl", "cm", "area"):
                    print("%-34s %-9.1e %-5s %14.7e %14.7e %10.2e" % (row["dv"], row["step"], fn, row[fn]["adjoint"],
                                                                     row[fn]["fd"], row[fn]["rel_err"]))
        return

    # ======================================================================
    # optimisation
    # ======================================================================
    def feasible(r):
        return (
            (not r["fail"])
            and abs(r["cl"] - a.cl) <= 1e-4
            and r["cm"] >= a.cm_min - 1e-4
            and r["area"] >= a.area_min - 1e-4
            and r["thk_min"] >= a.thick_min - 1e-3
        )

    def save_dvs(path, x, r=None, note=""):
        if not root:
            return
        d = {
            aname: np.ravel(x[aname]).tolist(),
            "shape": np.ravel(x["shape"]).tolist(),
            "shape_labels": labels,
            "meta": {
                "note": note,
                "coords": a.coords,
                "ffd_points": a.ffd_points,
                "ffd_file": setup["ffd_file"],
                "free_te_thickness": bool(a.free_te_thickness),
                "level": a.level,
                "units": "alpha in deg; shape = y displacement of FFD control points in length units (not scaled)",
            },
        }
        if r is not None:
            d["meta"]["result"] = jsonable({k: v for k, v in r.items() if k != "thk"})
        with open(path, "w") as f:
            json.dump(d, f, indent=1)

    def objfun(x):
        state["neval"] += 1
        r = evaluate(x)
        if r["fail"]:
            # failed mesh/flow solve: return a clearly worse point so that the line search backs off
            lg = state["last_good"] or r0
            solver.resetFlow(ap)
            funcs = {
                "obj": 3.0 * state["cd_start"] * a.obj_scale,
                "cl_con": lg["cl"],
                "cm_con": lg["cm"],
                "area": r["area"],
                "thk": r["thk"],
            }
            log("func", dict(r, cd=float("nan") if not np.isfinite(r["cd"]) else r["cd"]))
            return funcs, True
        state["last_good"] = r
        xc = {k: np.atleast_1d(np.array(v, dtype=float)).copy() for k, v in x.items()}
        if root and feasible(r) and (state["best"] is None or r["cd"] < state["best"][1]["cd"]):
            state["best"] = (xc, r)
        if root:
            state["round_pts"].append((xc, r))
        funcs = {"obj": r["cd"] * a.obj_scale, "cl_con": r["cl"], "cm_con": r["cm"], "area": r["area"], "thk": r["thk"]}
        log("func", r)
        return funcs, False

    def sensfun(x, funcs):
        state["nsens"] += 1
        g = gradients()
        fs = {
            "obj": {k: v * a.obj_scale for k, v in g["cd"].items()},
            "cl_con": g["cl"],
            "cm_con": g["cm"],
            "area": {"shape": g["area"]["shape"]},
            "thk": {"shape": g["thk"]["shape"]},
        }
        if root and state["last_good"] is not None:
            log("sens", state["last_good"])
            save_dvs(os.path.join(a.out, "design_variables_latest.json"), x, state["last_good"], "latest major iterate")
        return fs, g["fail"]

    def merit(r):
        """cd plus exact-penalty terms (weights ~2x the cd exchange rates); used to pick the restart point of a round."""
        if r["fail"]:
            return float("inf")
        return (
            r["cd"]
            + 0.15 * abs(r["cl"] - a.cl)
            + 0.10 * max(0.0, a.cm_min - r["cm"])
            + 0.50 * max(0.0, a.area_min - r["area"])
            + 0.05 * max(0.0, a.thick_min - r["thk_min"])
        )

    # The optimiser is run in "rounds": each round is a fresh SLSQP (or IPOPT) run of a few major
    # iterations inside a move-limit box around the current design (a crude trust region).  Plain
    # SLSQP has no step control and repeatedly overshot on this transonic problem (see README).
    # --move-limit 0 gives the classical single run.
    x_cur = {aname: np.array([alpha_start]), "shape": x_shape0.copy()}
    r_cur = r0
    delta = a.move_limit * chord
    remaining = a.max_iter
    round_len = a.round_iters  # doubled (up to 48) whenever a round ends well inside its move-limit box
    rounds, inform, converged, stop_reason = [], None, False, "iteration limit"
    iround = 0
    while True:
        iround += 1
        if delta > 0:
            k = max(min(round_len, remaining), 1)
            lo = np.maximum(-bnd, x_cur["shape"] - delta)
            hi = np.minimum(bnd, x_cur["shape"] + delta)
            if a.free_te_thickness and a.te_dv_min is not None:
                lo[-1] = max(lo[-1], a.te_dv_min * chord)  # keeps the trailing edge from closing further than this
            alo, ahi = x_cur[aname][0] - a.alpha_move, x_cur[aname][0] + a.alpha_move
        else:
            k = remaining
            lo, hi = -bnd * np.ones(ndv), bnd * np.ones(ndv)
            alo, ahi = alpha_start - 6.0, alpha_start + 6.0
        state["round_pts"] = [(x_cur, r_cur)]
        ns0 = state["nsens"]
        optProb = Optimization("airfoil drag minimisation (round %d)" % iround, objfun, comm=comm)
        optProb.addObj("obj")
        optProb.addVarGroup(aname, 1, "c", value=x_cur[aname], lower=alo, upper=ahi, scale=a.alpha_scale)
        optProb.addVarGroup("shape", ndv, "c", value=x_cur["shape"], lower=lo, upper=hi, scale=a.shape_scale / chord)
        optProb.addCon("cl_con", lower=a.cl, upper=a.cl, scale=a.cl_con_scale)
        optProb.addCon("cm_con", lower=a.cm_min, upper=None, scale=a.cm_con_scale)
        DVCon.addConstraintsPyOpt(optProb)
        if root and iround == 1:
            print(optProb, flush=True)
        if a.optimizer.upper() == "SLSQP":
            oo = {"ACC": a.opt_tol, "MAXIT": max(k - 1, 1), "IPRINT": 1,
                  "IFILE": os.path.join(a.out, "SLSQP_r%03d.out" % iround)}
        else:
            oo = {
                "max_iter": max(k - 1, 1),
                "tol": a.opt_tol,
                "print_level": 5,
                "output_file": os.path.join(a.out, "IPOPT_r%03d.out" % iround),
                "limited_memory_max_history": 30,
                "mu_strategy": "adaptive",
            }
        opt = OPT(a.optimizer.upper(), options=oo)
        sol = opt(optProb, sens=sensfun, storeHistory=os.path.join(a.out, "opt_hist_r%03d.hst" % iround))
        ctl = None
        if root:
            try:
                inform = {"value": int(sol.optInform.value), "message": str(sol.optInform.message)}
            except Exception:
                inform = {"value": None, "message": str(getattr(sol, "optInform", None))}
            used = max(state["nsens"] - ns0, 1)
            remaining -= used
            xb, rb = min(state["round_pts"], key=lambda p: merit(p[1]))
            gain = merit(r_cur) - merit(rb)
            step = float(np.abs(xb["shape"] - x_cur["shape"]).max())
            at_limit = delta > 0 and step >= delta * (1 - 1e-6)
            info_r = {"round": iround, "grad_evals": used, "move_limit": delta, "max_step": step, "at_move_limit": bool(at_limit),
                      "merit_gain_counts": gain * 1e4, "cd_counts": rb["cd"] * 1e4, "cl": rb["cl"], "cm": rb["cm"],
                      "inform": inform}
            rounds.append(info_r)
            print("ROUND " + json.dumps(jsonable(info_r)), flush=True)
            x_cur, r_cur = xb, rb
            done = False
            if delta <= 0:
                done, converged = True, bool(inform["value"] == 0)
                stop_reason = "single run: " + str(inform["message"])
            elif inform["value"] == 0 and not at_limit:
                done, converged, stop_reason = True, True, "optimizer converged inside the move-limit box"
            elif remaining <= 0:
                done = True
            else:
                if gain > 1e-7:
                    if at_limit:
                        delta = min(delta * 1.5, a.move_limit_max * chord)
                        round_len = a.round_iters
                    elif step < 0.5 * delta:
                        # steps are small compared with the box: let the quasi-Newton Hessian build up
                        round_len = min(2 * round_len, 48)
                else:
                    delta *= 0.5
                    if delta < 2e-5 * chord:
                        done, stop_reason = True, "no further progress (move limit collapsed below 2e-5 chord)"
            ctl = (done, x_cur, delta, remaining, round_len)
        ctl = comm.bcast(ctl, root=0)
        done, x_cur, delta, remaining, round_len = ctl
        if done:
            break

    # ---------------- final design = best-merit iterate; re-trim alpha if CL is not exactly on target
    xfin = x_cur
    src = "best-merit iterate of the last optimizer round"
    rf = evaluate(xfin, extra=True)
    if abs(rf["cl"] - a.cl) > 1e-5 and not rf["fail"]:
        solver.solveCL(ap, a.cl, alpha0=float(xfin[aname][0]), delta=0.05, tol=1e-6, autoReset=False, maxIter=25)
        xfin = {aname: np.array([float(np.real(ap.alpha))]), "shape": xfin["shape"]}
        rf = evaluate(xfin, extra=True)
        src += "; alpha re-trimmed with solveCL to the target CL"
    state["neval"] += 1
    log("final", rf)
    g = gradients()
    solver.writeSolution(baseName="final")
    cp_final = post_cp("final")
    loop_fin = current_loop()

    if root:
        # --- optimality: part of the (scaled) objective gradient not explained by active constraints/bounds
        sc_a, sc_s = a.alpha_scale, a.shape_scale / chord
        gobj = np.concatenate([g["cd"][aname] / sc_a, g["cd"]["shape"] / sc_s]) * a.obj_scale
        xs_ = np.ravel(xfin["shape"])
        at_bound = np.concatenate([[False], np.abs(np.abs(xs_) - bnd) < 1e-9])
        rows_, names_ = [], []

        def add(name, ga, gs):
            rows_.append(np.concatenate([np.atleast_1d(ga) / sc_a, np.ravel(gs) / sc_s]))
            names_.append(name)

        add("cl", g["cl"][aname], g["cl"]["shape"])
        if rf["cm"] - a.cm_min < 1e-4:
            add("cm", g["cm"][aname], g["cm"]["shape"])
        if rf["area"] - a.area_min < 1e-4:
            add("area", [0.0], g["area"]["shape"][0])
        for i in np.where(rf["thk"] - a.thick_min < 1e-3)[0]:
            add("thk_%d" % i, [0.0], g["thk"]["shape"][i])
        free = ~at_bound
        A = np.array(rows_)[:, free]
        lam, *_ = np.linalg.lstsq(A.T, gobj[free], rcond=None)
        resid = gobj[free] - A.T @ lam
        optimality = {
            "active_constraints": names_,
            "multipliers_scaled": lam.tolist(),
            "n_shape_dvs_at_bound": int(at_bound.sum()),
            "objective_gradient_norm_scaled": float(np.linalg.norm(gobj[free])),
            "reduced_gradient_norm_scaled": float(np.linalg.norm(resid)),
            "reduced_gradient_ratio": float(np.linalg.norm(resid) / max(np.linalg.norm(gobj[free]), 1e-300)),
            "note": "least-squares KKT residual of the scaled objective gradient w.r.t. active constraints; 0 = stationary",
        }

        # --- files
        save_dvs(os.path.join(a.out, "design_variables.json"), xfin, rf, src)
        DVGeo.writePlot3d(os.path.join(a.out, "ffd_final.xyz"))
        air = loop_fin[:n_air].copy()
        temid = 0.5 * (air[0] + air[-1])
        ile = int(np.argmax(np.linalg.norm(air - temid, axis=1)))
        chord_f = float(np.linalg.norm(temid - air[ile]))
        air_out = air.copy()
        if a.normalise:
            air_out = (air - air[ile]) / chord_f
        name = os.path.splitext(os.path.basename(a.coords))[0]
        dat = os.path.join(a.out, "optimized_airfoil.dat")
        write_selig(dat, air_out, "%s optimized (ADflow adjoint, M=%g Re=%g CL=%g, level %d)" % (name, a.mach, a.reynolds, a.cl, a.level))
        write_selig(os.path.join(a.out, "start_airfoil.dat"), loop_start[:n_air], "%s start-of-run surface mesh points" % name)
        # thickness ratio check directly from the exported points (independent of DVConstraints)
        thk_ratio_xy = None
        try:
            u0, l0 = split_surfaces(loop0[:n_air])
            u1, l1 = split_surfaces(air)
            xt = np.array([p[0] for p in setup["thk_pts"]])
            t0 = np.interp(xt, u0[:, 0], u0[:, 1]) - np.interp(xt, l0[:, 0], l0[:, 1])
            t1 = np.interp(xt, u1[:, 0], u1[:, 1]) - np.interp(xt, l1[:, 0], l1[:, 1])
            thk_ratio_xy = (t1 / t0).tolist()
            xgrid = np.linspace(setup["xmin"] + 0.002 * chord, setup["xmax"] - 0.002 * chord, 500)
            tmax0 = float((np.interp(xgrid, u0[:, 0], u0[:, 1]) - np.interp(xgrid, l0[:, 0], l0[:, 1])).max())
            tmax1 = float((np.interp(xgrid, u1[:, 0], u1[:, 1]) - np.interp(xgrid, l1[:, 0], l1[:, 1])).max())
        except Exception:
            tmax0 = tmax1 = None
        imin = int(np.argmin(rf["thk"]))
        out = {
            "solver": "ADflow + adjoint, pyGeo FFD, IDWarp, pyOptSparse %s" % a.optimizer.upper(),
            "coords": a.coords,
            "mach": a.mach,
            "reynolds": a.reynolds,
            "target_cl": a.cl,
            "cm_min": a.cm_min,
            "area_min": a.area_min,
            "thick_min": a.thick_min,
            "level": a.level,
            "cells": info["cells"],
            "mpi_procs": comm.size,
            "cl": rf["cl"],
            "cd": rf["cd"],
            "cd_counts": rf["cd"] * 1e4,
            "cd_pressure": rf.get("cdp"),
            "cd_viscous": rf.get("cdv"),
            "cm": rf["cm"],
            "cm_convention": "about quarter chord of the BASELINE chord line (%.6g, %.6g), positive nose-up (= -cmz of ADflow)" % (xq[0], xq[1]),
            "alpha_deg": rf["alpha"],
            "area_ratio": polygon_area(loop_fin) / polygon_area(loop0),
            "area_ratio_note": "polygon area of the deformed surface-mesh loop / baseline loop; area_ratio_dvcon is the DVConstraints value seen by the optimizer",
            "area_ratio_dvcon": rf["area"],
            "min_thickness_ratio": rf["thk_min"],
            "min_thickness_ratio_x": setup["thk_pts"][imin][0],
            "thickness_ratios_dvcon": rf["thk"].tolist(),
            "thickness_ratios_from_coordinates": thk_ratio_xy,
            "max_thickness_baseline": tmax0,
            "max_thickness_final": tmax1,
            "chord_final": chord_f,
            "flow_failed": rf["fail"],
            "feasible": feasible(rf),
            "iterations": state["nsens"],
            "n_function_evaluations": state["neval"],
            "n_gradient_evaluations": state["nsens"],
            "max_iter": a.max_iter,
            "converged": bool(converged),
            "stop_reason": stop_reason,
            "optimizer_inform": inform,
            "rounds": rounds,
            "iterations_note": "iterations = optimizer gradient evaluations (major iterations summed over all rounds)",
            "final_design_source": src,
            "optimality": optimality,
            "start": jsonable({k: v for k, v in r0.items() if k != "thk"}),
            "start_cd_counts": r0["cd"] * 1e4,
            "start_area_ratio": polygon_area(loop_start) / polygon_area(loop0),
            "restart_from": a.restart_from,
            "n_shape_dvs": ndv,
            "ffd_points": a.ffd_points,
            "shape_dv_bound": bnd,
            "shape_dv_max_abs": float(np.abs(xs_).max()),
            "cp_start": cp_start,
            "cp_final": cp_final,
            "files": {
                "coordinates": dat,
                "design_variables": os.path.join(a.out, "design_variables.json"),
                "history": hist_file,
                "optimizer_history": os.path.join(a.out, "opt_hist.hst"),
            },
            "wall_time_s": time.time() - t_start,
        }
        with open(os.path.join(a.out, "result.json"), "w") as f:
            json.dump(jsonable(out), f, indent=1)
        print("RESULT:", json.dumps(jsonable({k: v for k, v in out.items() if k not in ("thickness_ratios_dvcon", "thickness_ratios_from_coordinates")})), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("coords", help="airfoil coordinate file (Lednicer or Selig; Windows or WSL path)")
    p.add_argument("--mach", type=float, required=True)
    p.add_argument("--reynolds", type=float, required=True)
    p.add_argument("--cl", type=float, required=True, help="target lift coefficient (equality constraint)")
    p.add_argument("--cm-min", type=float, default=-1.0, help="floor on CM (quarter chord, nose-up positive)")
    p.add_argument("--level", type=int, default=2, choices=[0, 1, 2, 3])
    p.add_argument("--out", required=True, help="output DIRECTORY")
    p.add_argument("--max-iter", type=int, default=100, help="optimizer major iterations")
    p.add_argument("--extra-cl", default="", help="comma-separated extra lift points; objective = mean drag over all points")
    p.add_argument("--extra-ncycles", type=int, default=0, help="iteration cap for each solve of an extra lift point (0 = --ncycles)")
    p.add_argument("--ffd-points", type=int, default=24, help="total FFD control points in the x-y plane (2 rows)")
    p.add_argument("--restart-from", default=None, help="design_variables.json of a previous run (same --ffd-points)")
    p.add_argument("--stage", choices=["mesh", "opt"], required=True)
    p.add_argument("--workdir", default=None, help="scratch dir (default: <out>/work)")
    p.add_argument("--optimizer", default="SLSQP", choices=["SLSQP", "IPOPT", "slsqp", "ipopt"])
    p.add_argument("--opt-tol", type=float, default=1e-6, help="SLSQP ACC / IPOPT tol")
    p.add_argument("--move-limit", type=float, default=0.002,
                   help="initial move limit per round on control-point displacement / chord (0 = one classical run without move limits)")
    p.add_argument("--move-limit-max", type=float, default=0.006)
    p.add_argument("--round-iters", type=int, default=6, help="optimizer gradient evaluations per round")
    p.add_argument("--alpha-move", type=float, default=0.5, help="move limit on alpha per round, deg")
    p.add_argument("--area-min", type=float, default=1.0, help="area >= this x baseline area")
    p.add_argument("--area-stations", type=int, default=200)
    p.add_argument("--area-margin", type=float, default=0.001, help="area constraint covers x/c in [margin, 1-margin]")
    p.add_argument("--thick-min", type=float, default=0.15, help="thickness >= this x baseline thickness at each station")
    p.add_argument("--thick-stations", type=int, default=30)
    p.add_argument("--thick-x0", type=float, default=0.01)
    p.add_argument("--thick-x1", type=float, default=0.99)
    p.add_argument("--dv-bound", type=float, default=0.05, help="bound on control-point displacement / chord")
    p.add_argument("--free-te-thickness", action="store_true", help="also let the TE column open/close (default: TE column fixed)")
    p.add_argument("--te-dv-min", type=float, default=None, help="lowest value of the TE open/close variable (with --free-te-thickness)")
    p.add_argument("--ffd-xmargin", type=float, default=0.001)
    p.add_argument("--ffd-ymargin", type=float, default=0.02)
    p.add_argument("--normalise", action="store_true", help="translate/scale the exported coordinates to LE=(0,0), chord=1")
    p.add_argument("--obj-scale", type=float, default=100.0)
    # scaling matters for SLSQP (first step = steepest descent in scaled variables): with 100/1 the
    # first iterations overshot badly on RAE 2822 (CL 0.66, 244 counts); 300/3 gives ~0.05 % chord first steps
    p.add_argument("--shape-scale", type=float, default=300.0, help="optimizer variable = displacement/chord x this")
    p.add_argument("--alpha-scale", type=float, default=3.0)
    p.add_argument("--cl-con-scale", type=float, default=10.0)
    p.add_argument("--cm-con-scale", type=float, default=10.0)
    p.add_argument("--area-con-scale", type=float, default=10.0)
    p.add_argument("--alpha0", type=float, default=2.5)
    p.add_argument("--farfield", type=float, default=100.0)
    p.add_argument("--temperature", type=float, default=288.15)
    p.add_argument("--te-open", type=float, default=0.001)
    p.add_argument("--te-blend", type=float, default=0.25)
    p.add_argument("--l2conv", type=float, default=1e-10)
    p.add_argument("--adjoint-l2conv", type=float, default=1e-8)
    p.add_argument("--ncycles", type=int, default=20000)
    p.add_argument("--robust", action="store_true", help="more robust solver settings (use on level 0)")
    p.add_argument("--quiet", action="store_true", help=argparse.SUPPRESS)  # no-op (printIterations=False breaks solveCL's history)
    p.add_argument("--warp-evalmode", default="fast", choices=["fast", "exact"], help="IDWarp evalMode")
    p.add_argument("--warp-json", default=None, help="extra IDWarp options as a JSON dict")
    p.add_argument("--adflow-json", default=None, help="extra ADflow options as a JSON dict")
    p.add_argument("--check-grad", action="store_true", help="adjoint vs central finite differences, then exit")
    p.add_argument("--check-dvs", type=int, nargs="*", default=None, help="shape variable indices for --check-grad")
    p.add_argument("--fd-steps", type=float, nargs="*", default=[1e-4, 1e-5], help="FD steps (shape; alpha uses 10x, deg)")
    a = p.parse_args()
    a.coords = ra.to_wsl_path(a.coords)
    a.out = os.path.abspath(ra.to_wsl_path(a.out))
    a.workdir = os.path.abspath(ra.to_wsl_path(a.workdir)) if a.workdir else os.path.join(a.out, "work")
    if a.restart_from:
        a.restart_from = os.path.abspath(ra.to_wsl_path(a.restart_from))
    if a.stage == "mesh":
        stage_mesh(a)
    else:
        try:
            stage_opt(a)
        except BaseException:
            # an exception on one rank would otherwise leave the other ranks spinning forever
            import traceback

            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            from mpi4py import MPI

            MPI.COMM_WORLD.Abort(1)


if __name__ == "__main__":
    main()
