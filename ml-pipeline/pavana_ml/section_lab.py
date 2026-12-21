"""Common-solver airfoil benchmark and dataset generator.

Every airfoil (published references and our own) is run through the same 2D RANS pipeline:
the original project's SU2 8.6 section solver (Spalart-Allmaras, JST), the same Gmsh mesh
recipe at a stated mesh scale, and a fixed-angle bracket that matches the requested lift
coefficient to 1e-4. Each matched case is one benchmark row; every converged fixed-angle
solve on the way is kept as a dataset row (shape, Mach, Reynolds number, angle, CL, CD, Cm).

Modes
  bench   run every airfoil file in --airfoils at every condition in --conditions
  sample  endless: random smooth perturbations of the airfoils at random conditions
Stop either with a file named STOP in --out.
"""
import argparse
import hashlib
import json
import shutil
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import bridge
from .run_twist import utc

GRID = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, 161))
BUMP_PEAKS = np.array([0.05, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9])
HEAVY = ("restart_flow.csv", "seed_flow.csv", "flow.vtu", "airfoil.su2")


def _spline(t, values, query):
    """Natural cubic spline through (t, values), evaluated at query."""
    n = len(t)
    h = np.diff(t)
    a = np.zeros((n, n))
    rhs = np.zeros(n)
    a[0, 0] = a[-1, -1] = 1.0
    for i in range(1, n - 1):
        a[i, i - 1], a[i, i], a[i, i + 1] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        rhs[i] = 6 * ((values[i + 1] - values[i]) / h[i] - (values[i] - values[i - 1]) / h[i - 1])
    m = np.linalg.solve(a, rhs)
    k = np.clip(np.searchsorted(t, query) - 1, 0, n - 2)
    d0, d1 = query - t[k], t[k + 1] - query
    return ((m[k] * d1**3 + m[k + 1] * d0**3) / (6 * h[k]) + (values[k] / h[k] - m[k] * h[k] / 6) * d1
            + (values[k + 1] / h[k] - m[k + 1] * h[k] / 6) * d0)


def parse_coordinates(text):
    """Read Selig or Lednicer text. Returns one contour running upper TE -> LE -> lower TE."""
    rows = []
    for line in text.splitlines():
        parts = line.replace(",", " ").split()
        if len(parts) == 2:
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except ValueError:
                pass
    rows = np.array(rows)
    if len(rows) and rows[0, 0] > 1.5 and rows[0, 1] > 1.5:  # Lednicer point counts
        nu = int(round(rows[0, 0]))
        upper, lower = rows[1:1 + nu], rows[1 + nu:]
        rows = np.vstack((upper[::-1], lower[1:] if np.allclose(upper[0], lower[0]) else lower))
    keep = np.r_[True, np.linalg.norm(np.diff(rows, axis=0), axis=1) > 1e-9]
    return rows[keep]


def normalise(contour):
    """Smoothly resample a contour to unit chord on GRID. Returns (upper_y, lower_y)."""
    contour = np.asarray(contour, dtype=float)
    t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(contour, axis=0), axis=1))]
    fine = np.linspace(0.0, t[-1], 6001)
    x, y = _spline(t, contour[:, 0], fine), _spline(t, contour[:, 1], fine)
    nose = int(np.argmin(x))
    x0, chord = x[nose], max(x[0], x[-1]) - x[nose]
    x, y = (x - x0) / chord, (y - y[nose]) / chord
    first, second = (x[nose::-1], y[nose::-1]), (x[nose:], y[nose:])
    surfaces = []
    for sx, sy in (first, second):
        order = np.maximum.accumulate(sx)
        mask = np.r_[True, np.diff(order) > 0]
        surfaces.append(np.interp(GRID, sx[mask], sy[mask]))
    upper, lower = surfaces if surfaces[0].mean() >= surfaces[1].mean() else surfaces[::-1]
    upper[0] = lower[0] = 0.0
    if np.min((upper - lower)[1:-1]) <= 0:
        raise ValueError("surfaces cross")
    return upper, lower


def bumps(amplitudes):
    """Hicks-Henne bumps: 7 on the upper surface then 7 on the lower surface."""
    a = np.asarray(amplitudes, dtype=float).reshape(2, len(BUMP_PEAKS))
    basis = np.array([np.sin(np.pi * GRID ** (np.log(0.5) / np.log(p))) ** 3 for p in BUMP_PEAKS])
    return a[0] @ basis, a[1] @ basis


def geometry_facts(upper, lower):
    thickness = upper - lower
    camber = 0.5 * (upper + lower)
    area = float(np.sum(0.5 * (thickness[1:] + thickness[:-1]) * np.diff(GRID)))
    return {"max_thickness": float(thickness.max()), "x_max_thickness": float(GRID[thickness.argmax()]),
            "max_camber": float(camber[np.abs(camber).argmax()]), "area": area,
            "te_thickness": float(thickness[-1])}


def write_section(path, name, upper, lower):
    np.savetxt(path, np.column_stack((np.r_[GRID[::-1], GRID[1:]], np.r_[upper[::-1], lower[1:]])), fmt="%.10f",
               header=name, comments="")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("bench", "sample"))
    parser.add_argument("--airfoils", type=Path, required=True, help="folder of coordinate files (Selig or Lednicer)")
    parser.add_argument("--conditions", type=Path, required=True, help="JSON list of {name, mach, reynolds, target_cl}")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tools", type=Path, required=True)
    parser.add_argument("--mesh-scale", type=float, default=0.7)
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--timeout", type=int, default=2400)
    parser.add_argument("--amplitude", type=float, default=0.004, help="sample mode: largest bump height over chord")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    run(args)


def build(args):
    """Open the lab in args.out. Returns (parents, conditions, register, solve, db, lock)."""
    core, _, _, _ = bridge.codex()
    from integrations import airfoil_viscous_research as su2
    su2.INSTALL = args.tools / "SU2-8.6.0-win64-omp/SU2_CFD.exe"
    su2.MESHER = args.tools / "gmsh-4.15.2/gmsh.exe"
    if args.mesh_scale < 0.5:
        # The original mesher refuses scales under 0.5 (about 27k cells). For fine-mesh confirmation
        # the same recipe is reused with only that bound relaxed, in memory; the original file is untouched.
        import inspect
        source = inspect.getsource(su2.section_mesh)
        if ".5 <= scale <= 1." not in source:
            raise RuntimeError("mesh recipe changed; fine-mesh patch no longer applies")
        scope = {}
        exec(source.replace(".5 <= scale <= 1.", ".2 <= scale <= 1."), su2.__dict__, scope)
        su2.section_mesh = scope["section_mesh"]
    original_run = su2.run_su2
    su2.run_su2 = lambda store, attempt, candidate, point, timeout=840: original_run(
        store, attempt, candidate, point, timeout=max(timeout, args.timeout))
    conditions = json.loads(args.conditions.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sections").mkdir(exist_ok=True)
    db = sqlite3.connect(args.out / "lab.sqlite3", timeout=60, check_same_thread=False)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS shapes(sha TEXT PRIMARY KEY, name TEXT, parent TEXT, bumps TEXT, upper TEXT,
            lower TEXT, max_thickness REAL, x_max_thickness REAL, max_camber REAL, area REAL, te_thickness REAL);
        CREATE TABLE IF NOT EXISTS cases(sha TEXT, condition TEXT, mach REAL, reynolds REAL, target_cl REAL,
            mesh_scale REAL, status TEXT, cd REAL, cm REAL, alpha REAL, cells INTEGER, separation REAL,
            runtime_s REAL, utc TEXT, PRIMARY KEY(sha, mach, reynolds, target_cl, mesh_scale));
        CREATE TABLE IF NOT EXISTS solves(sha TEXT, mach REAL, reynolds REAL, mesh_scale REAL, alpha REAL, cl REAL,
            cd REAL, cm REAL, rms_density REAL, path TEXT, PRIMARY KEY(sha, mach, reynolds, mesh_scale, alpha));
    """)
    lock = threading.Lock()

    def register(name, upper, lower, parent=None, amplitudes=None):
        path = args.out / "sections" / f"{name}.dat"
        write_section(path, name, upper, lower)
        sha = core.digest(path)
        facts = geometry_facts(upper, lower)
        with lock, db:
            db.execute("INSERT OR IGNORE INTO shapes VALUES(?,?,?,?,?,?,?,?,?,?,?)", (
                sha, name, parent, json.dumps(amplitudes), json.dumps(np.round(upper, 8).tolist()),
                json.dumps(np.round(lower, 8).tolist()), facts["max_thickness"], facts["x_max_thickness"],
                facts["max_camber"], facts["area"], facts["te_thickness"]))
        return {"candidate": name, "section": path, "section_sha256": sha}

    def solve(job):
        candidate, condition = job
        if (args.out / "STOP").exists():
            return
        target = {"mach": condition["mach"], "reynolds": condition["reynolds"], "target_cl": condition["target_cl"],
                  "first_alpha_deg": condition.get("first_alpha_deg", 2.0)}
        key = (candidate["section_sha256"], target["mach"], target["reynolds"], target["target_cl"], args.mesh_scale)
        with lock:
            if db.execute("SELECT 1 FROM cases WHERE sha=? AND mach=? AND reynolds=? AND target_cl=? AND mesh_scale=?"
                          " AND status IN ('section_screen_met','mesh_rejected')", key).fetchone():
                return
        start = time.monotonic()
        description = {"revision": su2.REVISION, "sha256": candidate["section_sha256"], "point": target}
        if args.mesh_scale != 1.0:
            description["mesh_scale"] = args.mesh_scale
        folder = args.out / "a71-sections" / core.identity(description) / "cruise"
        try:
            receipt = su2.evaluate(args.out, candidate, "cruise", target, mesh_scale=args.mesh_scale,
                                   resume_interrupted=True)
            if receipt is None:
                receipt = json.loads((folder / "result.json").read_text())
        except Exception as error:
            receipt = {"status": f"error: {type(error).__name__}: {error}"[:200]}
        h = receipt.get("history") or {}
        ok = receipt["status"] == "section_screen_met"
        with lock, db:
            for probe in receipt.get("fixed_angle_probes") or []:
                p = probe.get("history")
                if p and p.get("steady_screen"):
                    db.execute("INSERT OR REPLACE INTO solves VALUES(?,?,?,?,?,?,?,?,?,?)", (
                        key[0], key[1], key[2], args.mesh_scale, p["alpha_deg"], p["cl"], p["cd"],
                        p["cmz_quarter_chord"], p["rms_density_log10"], probe.get("path")))
            db.execute("INSERT OR REPLACE INTO cases VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                *key[:1], condition["name"], *key[1:], receipt["status"], h.get("cd") if ok else None,
                h.get("cmz_quarter_chord") if ok else None, h.get("alpha_deg") if ok else None,
                (receipt.get("mesh_quality") or {}).get("cells"),
                (receipt.get("separation") or {}).get("area_weighted_indicator"), time.monotonic() - start, utc()))
        if receipt["status"] in ("section_screen_met", "mesh_rejected") and folder.is_dir():
            for item in folder.rglob("*"):  # keep histories, decks and surface pressures; drop the bulky fields
                if item.is_file() and item.name in HEAVY:
                    try:
                        item.unlink()
                    except OSError:
                        pass
        print(utc(), candidate["candidate"], condition["name"], receipt["status"], h.get("cd"), flush=True)

    parents = {}
    for path in sorted(args.airfoils.glob("*.dat")):
        try:
            upper, lower = normalise(parse_coordinates(path.read_text(errors="replace")))
        except Exception as error:
            print("skipped", path.name, error, flush=True)
            continue
        parents[path.stem] = (upper, lower)
    return parents, conditions, register, solve, db, lock


def run(args):
    parents, conditions, register, solve, db, lock = build(args)
    print(utc(), "airfoils", len(parents), "conditions", len(conditions), "mode", args.mode, flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        if args.mode == "bench":
            jobs = [(register(name, *surfaces), c) for c in conditions for name, surfaces in parents.items()]
            list(pool.map(solve, jobs))
        else:
            # first finish any benchmark rows added since the last bench pass (already solved ones are skipped)
            list(pool.map(solve, [(register(name, *surfaces), c) for c in conditions
                                  for name, surfaces in parents.items()]))
            rng = np.random.default_rng(args.seed)
            names = sorted(parents)
            while not (args.out / "STOP").exists():
                if shutil.disk_usage(args.out).free < 15 * 1024**3:
                    print(utc(), "paused: under 15 GB free", flush=True)
                    break
                batch = []
                for _ in range(args.workers * 2):
                    parent = names[rng.integers(len(names))]
                    upper, lower = parents[parent]
                    amplitudes = rng.uniform(-1, 1, 2 * len(BUMP_PEAKS)) * args.amplitude * rng.uniform(0.2, 1.0)
                    du, dl = bumps(amplitudes)
                    nu, nl = upper + du, lower + dl
                    if np.min((nu - nl)[1:-1] - 0.25 * (upper - lower)[1:-1]) <= 0:
                        continue
                    tag = hashlib.sha1(np.round(np.r_[nu, nl], 8).tobytes()).hexdigest()[:12]
                    base = conditions[rng.integers(len(conditions))]
                    condition = {"name": "sample", "reynolds": base["reynolds"],
                                 "mach": float(np.round(rng.uniform(0.66, 0.78), 3)),
                                 "target_cl": float(np.round(rng.uniform(0.35, 0.85), 3))}
                    batch.append((register(f"{parent}--{tag}", nu, nl, parent, np.round(amplitudes, 6).tolist()),
                                  condition))
                list(pool.map(solve, batch))
    print(db.execute("SELECT status, count(*) FROM cases GROUP BY status").fetchall())


if __name__ == "__main__":
    raise SystemExit(main())
