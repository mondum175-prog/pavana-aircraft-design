"""Map SU2 viscous section drag over the four camber controls.

Each sample is one airfoil run through the original 2D section pipeline (Mach 0.72,
Re 5.4e6, section CL 0.50). The table feeds a surrogate so the trimmed-drag search can
refuse airfoils that lose to the published section on viscous drag. Resumable.
"""
import argparse
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import bridge
from .run_trim_search import CAMBER_LIMITS
from .run_twist import utc
from .search import latin_hypercube


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tools", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--extra", type=str, help="JSON list of extra normalised camber points to run")
    parser.add_argument("--timeout", type=int, default=840)
    parser.add_argument("--mesh-scale", type=float, default=1.0)
    args = parser.parse_args(argv)
    core, study, _, geometry = bridge.codex()
    from integrations import airfoil_viscous_research as su2
    su2.INSTALL = args.tools / "SU2-8.6.0-win64-omp/SU2_CFD.exe"
    su2.MESHER = args.tools / "gmsh-4.15.2/gmsh.exe"
    original_run = su2.run_su2
    su2.run_su2 = lambda store, attempt, candidate, point, timeout=840: original_run(
        store, attempt, candidate, point, timeout=max(timeout, args.timeout))
    ctx = bridge.context()
    target = su2.COMPUTATIONAL_POINTS["cruise"]
    args.out.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.out / "viscous.sqlite3", timeout=30, check_same_thread=False)
    db.execute("CREATE TABLE IF NOT EXISTS samples(key TEXT PRIMARY KEY, u TEXT, status TEXT, cd REAL, cm REAL,"
               "alpha REAL, separation REAL, utc TEXT)")
    lock = threading.Lock()
    rng = np.random.default_rng(4070)
    corner = np.ones(4)
    points = [np.zeros(4), corner, -corner, np.array([1, -1, 0.323, -0.506]), np.array([1, -1, 1, -1]),
              np.array([-1, 1, -1, 1]), *(np.eye(4)), *(-np.eye(4))]
    points += list(latin_hypercube(max(0, args.samples - len(points)), 4, rng))
    if args.extra:
        points = [np.array(p, dtype=float) for p in json.loads(args.extra)]

    def solve(u):
        u = np.round(np.clip(u, -1, 1), 3)
        key = ",".join(f"{v:.3f}" for v in u)
        with lock:
            if db.execute("SELECT 1 FROM samples WHERE key=? AND status='section_screen_met'", (key,)).fetchone():
                return
        section = np.asarray(geometry.proposal(ctx["base"], u * CAMBER_LIMITS), dtype=float)
        folder = args.out / "sections"
        folder.mkdir(exist_ok=True)
        path = folder / f"{key.replace(',', '_')}.dat"
        np.savetxt(path, np.column_stack((np.r_[study.X[::-1], study.X[1:]], np.r_[section[0, ::-1], section[1, 1:]])),
                   fmt="%.10f", header=key, comments="")
        candidate = {"candidate": key, "section": path, "section_sha256": core.digest(path)}
        try:
            receipt = su2.evaluate(args.out, candidate, "cruise", target, mesh_scale=args.mesh_scale,
                                   resume_interrupted=True)
            if receipt is None:
                description = {"revision": su2.REVISION, "sha256": candidate["section_sha256"], "point": target}
                if args.mesh_scale != 1.0:
                    description["mesh_scale"] = args.mesh_scale
                k = core.identity(description)
                receipt = json.loads((args.out / "a71-sections" / k / "cruise/result.json").read_text())
        except Exception as error:
            receipt = {"status": f"error: {type(error).__name__}: {error}"[:200]}
        h = receipt.get("history") or {}
        ok = receipt["status"] == "section_screen_met"
        with lock, db:
            db.execute("INSERT OR REPLACE INTO samples VALUES(?,?,?,?,?,?,?,?)", (
                key, json.dumps(u.tolist()), receipt["status"], h.get("cd") if ok else None,
                h.get("cmz_quarter_chord") if ok else None, h.get("alpha_deg") if ok else None,
                (receipt.get("separation") or {}).get("area_weighted_indicator"), utc()))
        print(utc(), key, receipt["status"], h.get("cd"), flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(solve, points))
    print(db.execute("SELECT count(*),count(cd),min(cd) FROM samples").fetchall())


if __name__ == "__main__":
    raise SystemExit(main())
