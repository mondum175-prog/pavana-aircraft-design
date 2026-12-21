"""Continuous root/kink/tip twist search with a fixed airfoil.

Every design is measured with the same matched-lift VSPAERO contract as the published
reference. Resumable: all trials live in a SQLite file, so the same command continues
after a restart. Create a file named STOP in the work folder to pause cleanly.

The solver writes many small files, which a USB hard drive handles badly, so cases run in
`--work` on the internal NVMe. After every generation the finished cases are packed into one
zip on the archive drive (`--out`), together with a copy of the trial database and status.
"""
import argparse
import ctypes
import hashlib
import json
import shutil
import sqlite3
import threading
import zipfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import bridge
from .safeio import save_json
from .search import Plateau, latin_hypercube, surrogate_picks

QUANTUM_DEG = 0.001
RAM_CAP_BYTES = 48_000_000_000
PER_CASE_BYTES = 600_000_000
FAIL = 9.0


def utc():
    return datetime.now(timezone.utc).isoformat()


def memory_used():
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                    ("available", ctypes.c_ulonglong), ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong),
                    ("c", ctypes.c_ulonglong), ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong)]
    status = Status()
    status.length = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.total - status.available


def open_db(path):
    db = sqlite3.connect(path, timeout=30, check_same_thread=False)
    db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS trials(
            key TEXT PRIMARY KEY, delta TEXT NOT NULL, generation INTEGER NOT NULL, origin TEXT NOT NULL,
            status TEXT NOT NULL, score REAL, record TEXT NOT NULL, utc TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS meta(name TEXT PRIMARY KEY, value TEXT NOT NULL);
    """)
    return db


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--airfoil", choices=("best", "reference"), default="best")
    parser.add_argument("--out", type=Path, required=True, help="archive folder (Seagate)")
    parser.add_argument("--work", type=Path, required=True, help="fast scratch folder (internal NVMe)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--bound", type=float, default=4.0, help="largest twist change per station, degrees")
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--max-evals", type=int, default=4000)
    parser.add_argument("--mesh", type=int, nargs=2, help="spanwise and chordwise tessellation; default is the 7x17 contract mesh")
    parser.add_argument("--timeout", type=int, default=240, help="seconds per solver process")
    parser.add_argument("--seed-from", type=Path, help="trial database of a coarser search; its best designs join generation 0")
    parser.add_argument("--free-washout", action="store_true", help="drop the root>=kink>=tip twist ordering")
    args = parser.parse_args(argv)

    import cma

    ctx = bridge.context()
    base_twist = np.array(ctx["base_twist"])
    section = bridge.best_airfoil() if args.airfoil == "best" else bridge.reference_airfoil()
    reference = bridge.reference_points()
    archive_dir = args.out.resolve()
    archive_dir.mkdir(parents=True, exist_ok=True)
    out = args.work.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'trials.sqlite3').exists() and (archive_dir / 'trials.sqlite3').exists():
        shutil.copy2(archive_dir / 'trials.sqlite3', out / 'trials.sqlite3')  # resume from the archive
    db = open_db(out / "trials.sqlite3")
    contract = {"airfoil": args.airfoil, "bound_deg": args.bound, "base_twist": list(base_twist),
                "washout_ordering": not args.free_washout, "model_sha256": ctx["model_sha256"],
                "reference": reference, "quantum_deg": QUANTUM_DEG}
    options = {}
    get_reference = lambda: reference
    if args.mesh:
        # On a finer mesh the published reference is re-measured on that mesh, so ratios stay like for like.
        # It solves alongside the first designs; each design waits for it only when it is ready to be scored.
        contract["mesh"] = list(args.mesh)
        contract["reference"] = "published airfoil at stock twist, re-measured on this mesh"
        options = {"mesh": tuple(args.mesh), "timeout": args.timeout, "bracket": (-1.5, 0.5, 2.5)}
        pending = ThreadPoolExecutor(1).submit(
            bridge.evaluate, args.work.resolve() / "reference", "published-stock-twist", bridge.reference_airfoil(),
            list(ctx["base_twist"]), **options)

        def get_reference():
            measured = pending.result()
            if measured["status"] != "matched":
                raise RuntimeError(f"Published reference did not solve on mesh {args.mesh}: {measured.get('error')}")
            return [{"target_cl": p["target_cl"], "cdiw": p["cdiw"], "cmy": p["cmy"]} for p in measured["points"]]
    stored = db.execute("SELECT value FROM meta WHERE name='contract'").fetchone()
    if stored and json.loads(stored[0]) != contract:
        raise SystemExit("This output folder belongs to a different search contract")
    with db:
        db.execute("INSERT OR IGNORE INTO meta VALUES('contract',?)", (json.dumps(contract),))
    quantum = QUANTUM_DEG / args.bound
    lock = threading.Lock()

    def repair(u):
        """Clip to the box and keep washout monotone (root >= kink >= tip): no outboard wash-in."""
        u = np.clip(np.asarray(u, dtype=float), -1, 1)
        if not args.free_washout:
            twist = base_twist + u * args.bound
            twist[1] = min(twist[1], twist[0])
            twist[2] = min(twist[2], twist[1])
            u = np.clip((twist - base_twist) / args.bound, -1, 1)
        return np.rint(u / quantum) * quantum

    def key_of(u):
        return ",".join(str(int(v)) for v in np.rint(np.asarray(u) / quantum))

    def measure(job):
        u, generation, origin = job
        key = key_of(u)
        with lock:
            row = db.execute("SELECT score,status FROM trials WHERE key=?", (key,)).fetchone()
        if row:
            return u, row[0], row[1]
        twist = (base_twist + u * args.bound).round(6).tolist()
        name = f"g{generation:04d}-{hashlib.sha256(key.encode()).hexdigest()[:12]}"
        try:
            record = bridge.evaluate(out / "cases", name, section, twist, **options)
        except Exception as error:  # a broken case must not stop the campaign
            record = {"id": name, "status": "error", "points": [], "error": f"{type(error).__name__}: {error}"}
        result = bridge.score(record["points"], get_reference())
        value = result["mean_ratio"] if result else None
        record["comparison"] = result
        with lock, db:
            db.execute("INSERT OR REPLACE INTO trials VALUES(?,?,?,?,?,?,?,?)",
                       (key, json.dumps((u * args.bound).round(6).tolist()), generation, origin, record["status"],
                        value, json.dumps(record), utc()))
        return u, value, record["status"]

    def archive(generation):
        """One sequential zip per generation on the archive drive, then free the NVMe scratch."""
        folders = sorted((out / 'cases').glob(f'g{generation:04d}-*'))
        try:
            target = archive_dir / f'cases-g{generation:04d}.zip'
            with zipfile.ZipFile(target.with_suffix('.zip.part'), 'w', zipfile.ZIP_DEFLATED) as bundle:
                for folder in folders:
                    for item in sorted(folder.rglob('*')):
                        if item.is_file():
                            bundle.write(item, item.relative_to(out / 'cases'))
            target.with_suffix('.zip.part').replace(target)
            with lock:
                db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            shutil.copy2(out / 'trials.sqlite3', archive_dir / 'trials.sqlite3')
            if (out / 'status.json').exists():
                shutil.copy2(out / 'status.json', archive_dir / 'status.json')
        except OSError as error:  # an unplugged archive drive must not stop the search
            print(f'{utc()} archive skipped: {error}', flush=True)
            return
        for folder in folders:
            shutil.rmtree(folder, ignore_errors=True)

    def known():
        rows = db.execute("SELECT delta,score FROM trials WHERE score IS NOT NULL").fetchall()
        x = np.array([json.loads(r[0]) for r in rows], dtype=float).reshape(-1, 3) / args.bound
        return x, np.array([r[1] for r in rows], dtype=float)

    def best_row():
        return db.execute("SELECT key,delta,score,record FROM trials WHERE score IS NOT NULL "
                          "ORDER BY score LIMIT 1").fetchone()

    def status(phase, generation, workers, plateau):
        row = best_row()
        total, good = db.execute("SELECT count(*),count(score) FROM trials").fetchone()
        payload = {"updated_utc": utc(), "phase": phase, "generation": generation, "workers": workers,
                   "trials": total, "matched": good, "plateau_history": plateau.history[-12:], "contract": contract}
        if row:
            record = json.loads(row[3])
            delta = json.loads(row[1])
            payload["best"] = {"mean_ratio_vs_published": row[2], "improvement_percent": 100 * (1 - row[2]),
                               "twist_change_deg": dict(zip(bridge.STATIONS, delta)),
                               "twist_deg": dict(zip(bridge.STATIONS, (base_twist + delta).round(6).tolist())),
                               "points": record["points"], "comparison": record["comparison"], "case": record["id"]}
        save_json(out / "status.json", payload, required=False)
        return payload

    rng = np.random.default_rng(20261209)
    generation = (db.execute("SELECT max(generation) FROM trials").fetchone()[0] or -1) + 1
    plateau = Plateau(args.patience, args.tolerance)
    x, y = known()
    start = repair(x[int(np.argmin(y))]) if len(y) else np.zeros(3)
    sigma = 0.08 if len(y) > 40 else 0.25
    half = max(4, args.workers // 2)
    es = cma.CMAEvolutionStrategy(start.tolist(), sigma, {"bounds": [-1, 1], "popsize": half, "seed": 7137 + generation,
                                                          "verbose": -9})
    print(f"{utc()} twist search start airfoil={args.airfoil} generation={generation} known={len(y)}", flush=True)

    while True:
        if (out / "STOP").exists():
            status("paused", generation, 0, plateau)
            print(f"{utc()} STOP file present, pausing", flush=True)
            return 0
        total = db.execute("SELECT count(*) FROM trials").fetchone()[0]
        if total >= args.max_evals:
            status("evaluation_limit", generation, 0, plateau)
            return 0
        if shutil.disk_usage(out).free < 20 * 1024**3:
            status("paused_low_disk", generation, 0, plateau)
            return 1
        headroom = RAM_CAP_BYTES - memory_used()
        workers = int(max(2, min(args.workers, headroom // PER_CASE_BYTES)))

        x, y = known()
        seen = {r[0] for r in db.execute("SELECT key FROM trials")}
        seen_keys = {tuple(int(v) for v in k.split(",")) for k in seen}
        jobs = []
        if generation == 0:
            points = [np.zeros(3)] + [repair(p) for p in latin_hypercube(2 * args.workers - 1, 3, rng)]
            jobs = [(p, generation, "baseline" if i == 0 else "latin_hypercube") for i, p in enumerate(points)]
            if args.seed_from:
                coarse = sqlite3.connect(f"file:{args.seed_from}?mode=ro", uri=True)
                leaders = coarse.execute("SELECT delta FROM trials WHERE score IS NOT NULL ORDER BY score LIMIT 400").fetchall()
                picked = []
                for (delta,) in leaders:  # spread-out coarse leaders, so the fine search starts where coarse says to look
                    u = repair(np.array(json.loads(delta)) / args.bound)
                    if all(np.linalg.norm(u - q) > 0.08 for q in picked):
                        picked.append(u)
                    if len(picked) == args.workers // 2:
                        break
                jobs = jobs[:len(jobs) - len(picked)] + [(u, generation, "coarse_leader") for u in picked]
            asked = []
        else:
            asked = es.ask()
            jobs = [(repair(p), generation, "cma_es") for p in asked]
            for p in surrogate_picks(x, y, max(1, args.workers - len(jobs)), rng, seen=seen_keys,
                                     quantum=quantum, repair=repair):
                jobs.append((p, generation, "quadratic_surrogate"))
        with ThreadPoolExecutor(workers) as pool:
            results = list(pool.map(measure, jobs))
        values = [v for _, v, _ in results if v is not None]
        worst = max(values, default=1.0)
        if asked:
            es.tell(asked, [v if v is not None else worst + 0.05 for _, v, _ in results[:len(asked)]])
        row = best_row()
        if row:
            best_u = np.array(json.loads(row[1])) / args.bound
            if asked and row[2] < min((v for _, v, _ in results[:len(asked)] if v is not None), default=FAIL):
                es.inject([best_u.tolist()], force=True)
            reached = plateau.update(row[2])
        else:
            reached = False
        payload = status("searching", generation, workers, plateau)
        best = payload.get("best", {})
        print(f"{utc()} gen {generation} ran {len(jobs)} matched {len(values)} workers {workers} "
              f"best {best.get('improvement_percent')} twist {best.get('twist_change_deg')}", flush=True)
        archive(generation)
        generation += 1
        if reached:
            status("plateau", generation, 0, plateau)
            archive(generation)
            print(f"{utc()} plateau reached", flush=True)
            return 0
        if es.stop():
            x, y = known()
            es = cma.CMAEvolutionStrategy(repair(x[int(np.argmin(y))]).tolist(), 0.05,
                                          {"bounds": [-1, 1], "popsize": half, "seed": 7137 + generation, "verbose": -9})


if __name__ == "__main__":
    raise SystemExit(main())
