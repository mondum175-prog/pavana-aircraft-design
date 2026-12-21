"""Search four A-71 camber modes under the existing matched-lift solver contract."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time

import numpy as np

from ps.core import VSP, digest, identity, legacy, read
from . import airfoil_continuous as original
from . import airfoil_shape_geometry as geometry
from . import vspaero_airfoil_optimize_native as native
from . import vspaero_airfoil_study as study
from .native_case_storage import native_case_root
from .auxiliary_drag_policy import AUXILIARY_SOURCE, drag_stage_active, sample_integer_trials
from .wing_search_reference import training_drag_comparison
from .wing_search_resources import use_normal_windows_priority


STATE = original.STATE.parent / "shape_search"
SLOT_LIMIT = 40
MINIMUM_FREE = 24 * 1024**3
SCHEMA = "pavana-expanded-airfoil-search-v1"
LIMITS = np.asarray(geometry.LIMITS, dtype=float)
RESOLUTION = original.RESOLUTION
COORDINATE_COLUMNS = "fore,aft,mid,reflex"
STARTING_MODES = np.array([
    (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1),
])


def setup(legacy_dir):
    """Bind this lane to the existing installation and proven Section-11 evidence."""
    contract = read(legacy_dir / "contract.json")
    lineage = {"model_sha256": digest(study.MODEL), "ref_sha256": digest(study.REFERENCE),
               "vspscript_sha256": digest(VSP / "vspscript.exe"), "vspaero_sha256": digest(VSP / "vspaero.exe")}
    verified = {"version": 1, "lineage": lineage, "lift_targets": list(native.TARGETS),
                "mesh": list(study.GRID), "wake_nodes": study.WAKE_NODES,
                "wake_iterations": study.THIN.wake_iterations, "wake_relaxation": study.THIN.wake_relaxation,
                "lift_tolerance": native.LIFT_TOLERANCE, "offset_limits": original.LIMITS.tolist(),
                "pitch_preference": original.PITCH_PREFERENCE}
    if contract != verified or not np.array_equal(LIMITS[:2], original.LIMITS):
        raise RuntimeError("Expanded search and the original native contract differ")
    ref = study.references()
    reference = original.load_matched_training_baseline(contract, ref)
    state = read(legacy_dir / "status.json")
    live_reference = state.get("matched_training_baseline", {})
    if (reference.get("candidate_id") != "section-11" or live_reference.get("candidate_id") != "section-11"
            or live_reference.get("points") != reference.get("points")
            or live_reference.get("exhaustive_training_replay", {}).get("status") != "verified"):
        raise RuntimeError("Expanded search requires the verified, active Section-11 baseline")
    prior = read(original.PRIOR)
    if prior["lineage"] != lineage or prior["reference"] != ref:
        raise RuntimeError("Original-wing evidence for the pitching moment check is incompatible")
    stock = original.points_summary(prior["baseline"])
    for point in stock["points"]:
        original.verify_receipt(point)
    base = study.section(study.curves(study.wing_node(study.MODEL)[0])[study.STATION], study.X)
    pin = {"schema": SCHEMA, "basis": geometry.BASIS_VERSION, "geometry_source_sha256": digest(geometry.__file__),
           "parameter_names": list(geometry.PARAMETERS), "bounds": LIMITS.tolist(), "legacy_contract": contract,
           "baseline_id": reference["candidate_id"], "baseline_points": reference["points"],
           "flight_conditions": ref, "pitch_reference_id": stock["id"], "aggregate_slot_limit": SLOT_LIMIT}
    return pin, base, ref, reference, stock


def connect(path, pin):
    db = sqlite3.connect(path, timeout=15)
    db.row_factory = sqlite3.Row
    try:
        db.executescript("""
            PRAGMA journal_mode = WAL;
            CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS trials (
                fore INTEGER NOT NULL, aft INTEGER NOT NULL, mid INTEGER NOT NULL, reflex INTEGER NOT NULL,
                id TEXT NOT NULL UNIQUE, generation INTEGER NOT NULL, state TEXT NOT NULL,
                score REAL, pitch REAL, result TEXT, source TEXT NOT NULL DEFAULT 'legacy',
                PRIMARY KEY (fore, aft, mid, reflex), CHECK (mid != 0 OR reflex != 0)
            );
            CREATE INDEX IF NOT EXISTS trial_state_score ON trials(state, score);
        """)
        contract = json.dumps(pin, sort_keys=True, allow_nan=False)
        previous = db.execute("SELECT value FROM metadata WHERE name='contract'").fetchone()
        if previous and previous[0] != contract:
            raise RuntimeError("Expanded checkpoint belongs to a different shape or solver contract")
        with db:
            if "source" not in {row[1] for row in db.execute("PRAGMA table_info(trials)")}:
                db.execute("ALTER TABLE trials ADD COLUMN source TEXT NOT NULL DEFAULT 'legacy'")
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('contract',?)", (contract,))
            # The exclusive worker lock ensures these jobs belong to a prior invocation.
            db.execute("UPDATE trials SET state='queued' WHERE state='running'")
        return db
    except Exception:
        db.close()
        raise


def capacity(available_workers, active, live, configured, now):
    """Reserve all legacy slots it could dispatch before publishing its next snapshot."""
    updated = datetime.fromisoformat(live["updated_utc"])
    if not 0 <= (now - updated).total_seconds() <= 45 or live["solver_threads"] != 1:
        return 0
    if configured["solver_threads"] != 1 or live["worker_count"] != configured["workers"]:
        return 0
    if (not 1 <= configured["workers"] <= SLOT_LIMIT or live["phase"] not in ("searching", "waiting_for_memory")
            or live.get("matched_training_baseline", {}).get("candidate_id") != "section-11"
            or live.get("paper_benchmark", {}).get("passed") is True):
        return 0
    reserved = max(configured["workers"], len(live["active"]))
    return max(0, min(available_workers, SLOT_LIMIT - reserved) - active)


def current_legacy(directory, expected_contract, workers, active):
    state = {}
    try:
        state = read(directory / "status.json")
        if (directory / "STOP").exists() or read(directory / "contract.json") != expected_contract:
            return state, 0
        configured = read(directory / "worker-resources.json")
        return state, capacity(workers, active, state, configured, datetime.now(timezone.utc))
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return state, 0


def top(db, pitch=False):
    screen = " AND pitch <= ?" if pitch else ""
    row = db.execute("SELECT result FROM trials WHERE state='matched'" + screen + " ORDER BY score,id LIMIT 1",
                     (original.PITCH_PREFERENCE,) if pitch else ()).fetchone()
    return json.loads(row["result"]) if row else None


def legacy_anchor(state, name):
    leader = state.get(name)
    if not leader:
        return np.zeros(4)
    return np.asarray([*leader["offsets"], 0.0, 0.0]) / LIMITS


def proposal_order(db, pool, rng, size):
    """Reserve evaluations for drag, pitch tradeoffs and unexplored shapes."""
    query = f"SELECT {COORDINATE_COLUMNS},score,pitch FROM trials WHERE state='matched'"
    recent = db.execute(query + " ORDER BY rowid DESC LIMIT 96").fetchall()
    leaders = db.execute(query + " ORDER BY score LIMIT 24").fetchall()
    balanced = db.execute(query + " AND pitch<=? ORDER BY score LIMIT 24", (original.PITCH_PREFERENCE,)).fetchall()
    measured = list({tuple(row[:4]): tuple(row[4:]) for row in recent + leaders + balanced}.items())
    if len(measured) < 8:
        return rng.permutation(len(pool))[:size]
    coordinates, values = zip(*measured)
    normalized = np.asarray(coordinates) / RESOLUTION / LIMITS
    d2 = np.square(pool[:, None] - normalized[None, :]).sum(axis=2)
    nearest = d2.argmin(axis=1)
    distance = np.sqrt(d2[np.arange(len(pool)), nearest])
    weights = 1.0 / (d2 + 0.015)**2
    prediction = weights @ np.asarray(values) / weights.sum(axis=1, keepdims=True)
    drag, pitch = prediction.T
    utilities = (drag - .006 * distance, drag + .7 * np.maximum(pitch - original.PITCH_PREFERENCE, 0), -distance)
    selected = []
    for step in range(min(size, len(pool))):
        utility = utilities[(0, 1, 0, 2)[step % 4]].copy()
        if selected:
            separation = np.linalg.norm(pool[:, None] - pool[selected][None, :], axis=2).min(axis=1)
            utility += .2 * np.maximum(.12 - separation, 0)
            utility[selected] = np.inf
        selected.append(int(utility.argmin()))
    return selected


def plan(db, generation, size, legacy_state):
    rng = np.random.default_rng(np.random.SeedSequence([711126, generation]))
    drag = legacy_anchor(legacy_state, "best_drag")
    pitch = legacy_anchor(legacy_state, "best_moment_tradeoff")
    if generation <= 2:
        anchor = drag if generation == 1 else pitch
        pool = np.column_stack((np.tile(anchor[:2], (len(STARTING_MODES), 1)), STARTING_MODES))
    else:
        candidates = [drag, pitch]
        candidates.extend(np.asarray(row["offsets"]) / LIMITS for row in (top(db), top(db, True)) if row)
        local = [anchor + rng.normal(size=(80, 4)) * radius for anchor in candidates for radius in (.05, .16, .4)]
        pool = np.clip(np.concatenate([rng.uniform(-1, 1, (240, 4)), *local]), -1, 1)
    keys = dict.fromkeys(original.key(row * LIMITS) for row in pool)
    seen = {tuple(row) for row in db.execute(f"SELECT {COORDINATE_COLUMNS} FROM trials")}
    untested = [row for row in keys if row not in seen and (row[2] or row[3])]
    if not untested:
        return
    subset = (range(min(size, len(untested))) if generation <= 2 else
              proposal_order(db, np.asarray(untested) / RESOLUTION / LIMITS, rng, size))
    jobs = []
    for index in subset:
        coords = untested[index]
        run_id = "shape-" + identity([geometry.BASIS_VERSION, *coords])[:18]
        jobs.append((*coords, run_id, generation))
    with db:
        db.executemany("INSERT INTO trials (fore,aft,mid,reflex,id,generation,state) VALUES (?,?,?,?,?,?,'queued')", jobs)


def plan_auxiliary(db, generation, size, legacy_state):
    # The two legacy fore/aft controls are identical in this geometry basis.
    anchor = legacy_anchor(legacy_state, "best_drag")
    offsets = sample_integer_trials(db, COORDINATE_COLUMNS, LIMITS, RESOLUTION, generation, size + 4,
                                    "expanded", anchor=anchor)
    jobs = [(*row, "shape-" + identity([geometry.BASIS_VERSION, *row])[:18], generation, AUXILIARY_SOURCE)
            for row in offsets if row[2] or row[3]][:size]
    with db:
        db.executemany("INSERT INTO trials(fore,aft,mid,reflex,id,generation,source,state) "
                       "VALUES (?,?,?,?,?,?,?,'queued')", jobs)


def store(db, case, future, baseline, stock):
    score, pitch = None, None
    try:
        result = future.result()
        _, pitch = original.measured(result, stock)
        if result["status"] == "matched":
            comparison = training_drag_comparison(result["points"], baseline)
            if comparison is None:
                raise ValueError("Expanded solve did not match the Section-11 lift contract")
            result.update(improvement_vs_section11_percent=comparison["mean_improvement_percent"],
                          improves_at_all_lift_points=comparison["improves_at_all_lift_points"],
                          max_extra_abs_cmy=pitch, pitch_preference_met=pitch <= original.PITCH_PREFERENCE)
            score = 1.0 - comparison["mean_improvement_percent"] / 100.0
    except Exception as error:
        result = {"id": case, "status": "native_failed", "error": str(error)}
        score, pitch = None, None
    result["native_gate"] = "matched_lift_screen" if score is not None else "no_comparable_drag"
    result["full_aircraft_benchmark_verified"] = False
    with db:
        db.execute("UPDATE trials SET state=?,score=?,pitch=?,result=? WHERE id=?",
                   (result["status"], score, pitch, json.dumps(result, allow_nan=False), case))
    print(f"{original.utc()} {case} {result['status']} Section-11 ratio={score}", flush=True)


def publish(db, directory, pin, workers, active, state, phase, resources, *, native_output_root=None, auxiliary=False):
    from runner import save

    legacy_active = len(state.get("active", []))
    counts = {row[0]: row[1] for row in db.execute("SELECT state,COUNT(*) FROM trials GROUP BY state")}
    save(directory / "status.json", {"schema": SCHEMA, "updated_utc": original.utc(), "pid": os.getpid(),
         "phase": phase, "parameter_names": pin["parameter_names"], "bounds": pin["bounds"],
         "shape_basis": pin["basis"], "baseline_id": pin["baseline_id"], "worker_count": workers,
         "active": list(active), "legacy_active": legacy_active, "legacy_target": state.get("worker_count"),
         "aggregate_active": legacy_active + len(active), "slot_limit": SLOT_LIMIT, "new_trials": counts,
         "best_drag": top(db), "best_pitch_eligible": top(db, True),
         "legacy_incumbent_vs_training_percent": state.get("best_vs_training_baseline", {}).get("mean_improvement_percent"),
         "native_gate": "section-11_matched_lift_screen", "full_aircraft_benchmark_verified": False,
         "acquisition": AUXILIARY_SOURCE if auxiliary else "existing",
         "resources": resources, "native_output_root": str(native_output_root) if native_output_root else None})


def run(directory, legacy_dir, workers):
    from runner import save

    auxiliary = drag_stage_active()
    source_clause = " AND source=?" if auxiliary else ""
    source_args = (AUXILIARY_SOURCE,) if auxiliary else ()
    pin, base, ref, baseline, stock = setup(legacy_dir)
    contract = pin["legacy_contract"]
    cohort = replace(study.THIN, directory=native_case_root(directory))
    pending = {}
    with (study.lock(replace(cohort, directory=directory)), closing(connect(directory / "search.sqlite3", pin)) as db,
          ThreadPoolExecutor(max_workers=workers) as executor):
        save(directory / "contract.json", pin)
        generation = db.execute("SELECT COALESCE(MAX(generation),0) FROM trials").fetchone()[0]
        while True:
            state, slots = current_legacy(legacy_dir, contract, workers, len(pending))
            memory, resources = original.admission(workers, len(pending), state.get("advisor_requests", 0))
            selected_output = native_case_root(directory)
            if selected_output != cohort.directory:
                cohort = replace(cohort, directory=selected_output)
            if (directory / "STOP").exists():
                phase = "paused"
            elif state.get("phase") == "success":
                phase = "success"
            elif shutil.disk_usage(directory).free < MINIMUM_FREE:
                phase = "waiting_for_disk"
            elif not slots:
                phase = "searching" if pending else "waiting_for_slots"
            elif not memory:
                phase = "waiting_for_memory"
            else:
                phase = "searching"
                available = min(slots, memory)
                if not db.execute(f"SELECT 1 FROM trials WHERE state='queued'{source_clause} LIMIT 1",
                                  source_args).fetchone():
                    generation += 1
                    proposer = plan_auxiliary if auxiliary else plan
                    proposer(db, generation, workers, state)
                jobs = list(db.execute(f"SELECT {COORDINATE_COLUMNS},id FROM trials WHERE state='queued'{source_clause} "
                                       "ORDER BY generation,rowid LIMIT ?", (*source_args, available)))
                for row in jobs:
                    controls = np.asarray(row[:4]) / RESOLUTION
                    case = row["id"]
                    with db:
                        db.execute("UPDATE trials SET state='running' WHERE id=?", (case,))
                    future = executor.submit(geometry.evaluate, case, controls, base, ref, cohort, contract["lineage"],
                                             timeout=original.NATIVE_PROCESS_TIMEOUT_S, solver_threads=1)
                    pending[future] = case
            publish(db, directory, pin, workers, list(pending.values()), state, phase, resources,
                    native_output_root=cohort.directory, auxiliary=auxiliary)
            if not pending:
                if phase in ("paused", "success"):
                    return
                time.sleep(3)
                continue
            completed, _ = wait(tuple(pending), timeout=3, return_when=FIRST_COMPLETED)
            for future in completed:
                store(db, pending.pop(future), future, baseline, stock)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, default=STATE)
    parser.add_argument("--legacy-state-dir", type=Path, default=original.STATE)
    parser.add_argument("--workers", type=int, choices=range(1, SLOT_LIMIT), default=8)
    parser.add_argument("--normal-priority", action="store_true")
    parser.add_argument("--performance-cores", action="store_true")
    args = parser.parse_args(argv)
    directory, legacy_dir = args.state_dir.resolve(), args.legacy_state_dir.resolve()
    if (legacy_dir != original.STATE.resolve() or directory == legacy_dir or directory.parent != legacy_dir.parent):
        parser.error("Use separate state directories under the local airfoil workspace")
    if args.normal_priority and os.name == "nt":
        use_normal_windows_priority()
    if args.performance_cores and os.name == "nt":
        print(f"Expanded airfoil processor affinity: {original.use_performance_windows_cores():#x}", flush=True)
    directory.mkdir(parents=True, exist_ok=True)
    legacy()
    run(directory, legacy_dir, args.workers)


if __name__ == "__main__":
    main()
