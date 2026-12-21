"""Search airfoil camber and wing twist together, scoring trimmed wing-plus-tail induced drag.

The wing-alone score rewards nose-down pitching moment that the tail then has to cancel,
so this search scores what the aircraft pays after trim. Seven variables: four camber
controls at the kink section and root / kink / tip twist. A design counts only if it
trims at all three lift points inside the control limits with static margin in range.
Resumable; a file named STOP in the work folder pauses it.
"""
import argparse
import hashlib
import json
import shutil
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import aircraft, bridge
from .run_twist import memory_used, utc
from .safeio import save_json
from .search import Plateau, latin_hypercube, surrogate_picks

CAMBER_LIMITS = np.array([0.0075, 0.01125, 0.002, 0.002])
QUANTUM = 1e-3
SEARCH_CM_TOLERANCE = 3e-3  # the solver's wake makes Cm slightly noisy; final claims re-check at 1e-3


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--mesh", type=int, nargs=2, default=(7, 17))
    parser.add_argument("--designs", type=int, default=5, help="designs solved at once (each uses up to 3 solvers)")
    parser.add_argument("--bound", type=float, default=4.0)
    parser.add_argument("--kink-washin", type=float, default=0.0,
                        help="degrees the kink twist may exceed the root; the tip always stays lowest (tip-stall safety)")
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--tolerance", type=float, default=2e-4)
    parser.add_argument("--max-evals", type=int, default=5000)
    parser.add_argument("--seed-from", type=Path)
    parser.add_argument("--section", type=Path, help="coordinate file to use as the wing section instead of the camber controls")
    parser.add_argument("--fix-camber", type=str, help="comma list of four normalised camber controls to hold fixed")
    args = parser.parse_args(argv)
    import cma

    _, _, _, geometry = bridge.codex()
    ctx = bridge.context()
    base_twist = np.array(ctx["base_twist"])
    fixed = bridge.section_from_dat(args.section) if args.section else None
    out = args.work.resolve()
    out.mkdir(parents=True, exist_ok=True)
    mesh = tuple(args.mesh)
    db = sqlite3.connect(out / "trials.sqlite3", timeout=30, check_same_thread=False)
    db.executescript("PRAGMA journal_mode=WAL; CREATE TABLE IF NOT EXISTS trials(key TEXT PRIMARY KEY, u TEXT NOT NULL,"
                     "generation INTEGER NOT NULL, origin TEXT NOT NULL, status TEXT NOT NULL, score REAL,"
                     "feasible INTEGER NOT NULL, record TEXT NOT NULL, utc TEXT NOT NULL);")
    lock = threading.Lock()
    inner = ThreadPoolExecutor(3 * args.designs)

    baseline = aircraft.trim(out / "reference", "published-stock-twist", bridge.reference_airfoil(), base_twist.tolist(),
                             mesh=mesh, pool=inner)
    if baseline["status"] != "trimmed":
        raise SystemExit(f"Published reference did not trim on mesh {mesh}: {baseline}")
    reference = [p["cdiw"] for p in baseline["points"]]

    def repair(u):
        u = np.clip(np.asarray(u, dtype=float), -1, 1)
        if args.fix_camber:
            u[:4] = [float(v) for v in args.fix_camber.split(",")]
        twist = base_twist + u[4:] * args.bound
        twist[1] = min(twist[1], twist[0] + args.kink_washin)  # washout ordering: no outboard wash-in by default
        twist[2] = min(twist[2], twist[1], twist[0])
        u[4:] = np.clip((twist - base_twist) / args.bound, -1, 1)
        return np.rint(u / QUANTUM) * QUANTUM

    def key_of(u):
        return ",".join(str(int(v)) for v in np.rint(np.asarray(u) / QUANTUM))

    def measure(job):
        u, generation, origin = job
        key = key_of(u)
        with lock:
            row = db.execute("SELECT score FROM trials WHERE key=?", (key,)).fetchone()
        if row:
            return u, row[0]
        section = fixed if fixed is not None else geometry.proposal(ctx["base"], u[:4] * CAMBER_LIMITS)
        twist = (base_twist + u[4:] * args.bound).round(6).tolist()
        name = f"g{generation:04d}-{hashlib.sha256(key.encode()).hexdigest()[:12]}"
        try:
            record = aircraft.trim(out / "cases", name, section, twist, mesh=mesh, pool=inner)
        except Exception as error:
            record = {"id": name, "status": "error", "points": [], "errors": [f"{type(error).__name__}: {error}"]}
        points = record["points"]
        usable = (len(points) == 3 and all("cdiw" in p and abs(p["cl_residual"]) < aircraft.CL_TOLERANCE
                                           and abs(p["cm_residual"]) < SEARCH_CM_TOLERANCE for p in points))
        value, feasible = None, False
        if usable:
            ratios = [p["cdiw"] / r for p, r in zip(points, reference)]
            margin = record["static_margin_fraction_of_reference_chord"]
            feasible = (all(p["within_control_limits"] for p in points)
                        and aircraft.STATIC_MARGIN_RANGE[0] <= margin <= aircraft.STATIC_MARGIN_RANGE[1])
            value = float(np.mean(ratios)) + (0.0 if feasible else 0.05)
            record["comparison"] = {"ratios": ratios, "mean_ratio": float(np.mean(ratios)),
                                    "improves_at_all_lift_points": all(r < 1 for r in ratios), "feasible": feasible}
        with lock, db:
            db.execute("INSERT OR REPLACE INTO trials VALUES(?,?,?,?,?,?,?,?,?)",
                       (key, json.dumps(np.asarray(u).round(6).tolist()), generation, origin, record["status"], value,
                        int(feasible), json.dumps(record), utc()))
        shutil.rmtree(out / "cases" / name, ignore_errors=True)  # the record keeps every number; scratch stays small
        return u, value

    def known():
        rows = db.execute("SELECT u,score FROM trials WHERE score IS NOT NULL").fetchall()
        return (np.array([json.loads(r[0]) for r in rows], dtype=float).reshape(-1, 7),
                np.array([r[1] for r in rows], dtype=float))

    def status(phase, generation, plateau):
        row = db.execute("SELECT u,score,record FROM trials WHERE feasible=1 ORDER BY score LIMIT 1").fetchone()
        total, good, feasible = db.execute("SELECT count(*),count(score),sum(feasible) FROM trials").fetchone()
        payload = {"updated_utc": utc(), "phase": phase, "generation": generation, "trials": total, "scored": good,
                   "feasible": feasible, "mesh": list(mesh), "plateau_history": plateau.history[-12:],
                   "reference_trimmed_cdiw": reference,
                   "reference_static_margin": baseline["static_margin_fraction_of_reference_chord"]}
        if row:
            u, record = np.array(json.loads(row[0])), json.loads(row[2])
            payload["best"] = {
                "mean_ratio_vs_published_trimmed": row[1], "improvement_percent": 100 * (1 - row[1]),
                "camber_controls_over_chord": (u[:4] * CAMBER_LIMITS).round(7).tolist(),
                "camber_controls_normalised": u[:4].tolist(),
                "twist_change_deg": dict(zip(bridge.STATIONS, (u[4:] * args.bound).round(4).tolist())),
                "twist_deg": dict(zip(bridge.STATIONS, (base_twist + u[4:] * args.bound).round(6).tolist())),
                "static_margin": record["static_margin_fraction_of_reference_chord"],
                "points": record["points"], "comparison": record["comparison"]}
        save_json(out / "status.json", payload, required=False)
        return payload

    rng = np.random.default_rng(20261210)
    generation = (db.execute("SELECT max(generation) FROM trials").fetchone()[0] or -1) + 1
    plateau = Plateau(args.patience, args.tolerance)
    batch = 3 * args.designs
    x, y = known()
    start = repair(x[int(np.argmin(y))]) if len(y) else np.zeros(7)
    make = lambda centre, sigma: cma.CMAEvolutionStrategy(
        list(centre), sigma, {"bounds": [-1, 1], "popsize": max(6, batch // 2), "seed": 99 + generation, "verbose": -9})
    es = make(start, 0.15 if len(y) > 80 else 0.3)
    print(f"{utc()} trimmed search start mesh={mesh} generation={generation} known={len(y)} "
          f"reference={reference}", flush=True)
    while True:
        if (out / "STOP").exists():
            status("paused", generation, plateau)
            return 0
        if db.execute("SELECT count(*) FROM trials").fetchone()[0] >= args.max_evals:
            status("evaluation_limit", generation, plateau)
            return 0
        if shutil.disk_usage(out).free < 20 * 1024**3 or memory_used() > 52_000_000_000:
            status("paused_low_resources", generation, plateau)
            return 1
        x, y = known()
        seen = {tuple(int(v) for v in k[0].split(",")) for k in db.execute("SELECT key FROM trials")}
        asked = []
        if generation == 0:
            corner = np.array([1, 1, 1, 1, 0, 0, 0], dtype=float)
            seeds = [np.zeros(7), corner, -corner, np.r_[0, 0, 0, 0, -0.5, -0.5, -0.5], np.r_[0, 0, 0, 0, 0.25, 0.4, 1.0]]
            if args.seed_from:
                coarse = sqlite3.connect(f"file:{args.seed_from}?mode=ro", uri=True)
                for (u,) in coarse.execute("SELECT u FROM trials WHERE feasible=1 ORDER BY score LIMIT 300"):
                    u = repair(np.array(json.loads(u)))
                    if all(np.linalg.norm(u - q) > 0.15 for q in seeds):
                        seeds.append(u)
                    if len(seeds) >= 5 + 2 * batch:
                        break
            points = [repair(p) for p in seeds] + [repair(p) for p in latin_hypercube(max(0, 4 * batch - len(seeds)), 7, rng)]
            jobs = [(p, generation, "seed" if i < len(seeds) else "latin_hypercube") for i, p in enumerate(points)]
        else:
            asked = es.ask()
            jobs = [(repair(p), generation, "cma_es") for p in asked]
            for p in surrogate_picks(x, y, batch - len(jobs), rng, seen=seen, quantum=QUANTUM, repair=repair):
                jobs.append((p, generation, "quadratic_surrogate"))
        with ThreadPoolExecutor(args.designs) as pool:
            results = list(pool.map(measure, jobs))
        values = [v for _, v in results if v is not None]
        worst = max(values, default=1.2)
        if asked:
            es.tell(asked, [v if v is not None else worst + 0.05 for _, v in results[:len(asked)]])
        x, y = known()
        reached = plateau.update(float(y.min())) if len(y) else False
        payload = status("searching", generation, plateau)
        best = payload.get("best", {})
        print(f"{utc()} gen {generation} ran {len(jobs)} scored {len(values)} best {best.get('improvement_percent')} "
              f"camber {best.get('camber_controls_normalised')} twist {best.get('twist_change_deg')} "
              f"margin {best.get('static_margin')}", flush=True)
        generation += 1
        if reached:
            status("plateau", generation, plateau)
            print(f"{utc()} plateau reached", flush=True)
            return 0
        if len(y) and (asked and float(y.min()) < min((v for _, v in results[:len(asked)] if v is not None), default=9)):
            es.inject([x[int(np.argmin(y))].tolist()], force=True)
        if es.stop():
            es = make(repair(x[int(np.argmin(y))]), 0.08)


if __name__ == "__main__":
    raise SystemExit(main())
