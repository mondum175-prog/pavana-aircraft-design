"""Feed the running A-71 searches with native-measured pitch and drag challengers."""
import argparse
from collections import namedtuple
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import time

import numpy as np

from ps.core import ROOT, digest, identity, read, save, utc


WORK = ROOT.parents[1] / "work" / "airfoil_tandem"
MASTER = ROOT / "artifacts" / "master_campaign"
BENCHMARK = ROOT.parent / "Pristine_Skies_Benchmark" / "benchmark.v1.json"
STATE = WORK / "pitch_guidance"
LIMIT = .005
QUANTA = 1_000_000
INTERIOR = .98
MIN_FREE = 24 * 1024**3
REVISION = "pavana-a71-pitch-guidance-v1"
LANES = ("wing", "expanded", "legacy")
PathSpec = namedtuple("PathSpec", "directory bounds table basis")


def connect(path, *, writable=False):
    uri = path.resolve().as_uri() + ("?mode=rw" if writable else "?mode=ro")
    return sqlite3.connect(uri, uri=True, timeout=5)


def live_config(db, lane, directory, benchmark_sha):
    """Validate the current frozen worker contract before adding candidate inputs."""
    if lane == "wing":
        source = directory / "reference.json"
        before = digest(source)
        reference = read(source)
        pin = db.execute("SELECT value FROM settings WHERE key='reference_sha256'").fetchone()
        names = ["root_fore", "root_aft", "kink_fore", "kink_aft", "tip_fore", "tip_aft"]
        if (not pin or pin[0] != before or digest(source) != before
                or reference.get("offset_names") != names
                or reference.get("pitch_preference_max_extra_abs_cmy") != LIMIT
                or reference["native_contract"]["benchmark_sha256"] != benchmark_sha):
            raise RuntimeError("Wing search is missing the expected native reference pin")
        # These are the existing native worker's six installed bounds.
        bounds = [1500, 1500, 7500, 11250, 1500, 1500]
        return PathSpec(directory, np.asarray(bounds, dtype=np.int64), "queue", None)

    contract = read(directory / "contract.json")
    pin = db.execute("SELECT value FROM metadata WHERE name='contract'").fetchone()
    bounds = np.rint(np.asarray(contract["bounds"], dtype=float) * QUANTA).astype(np.int64)
    live = read(WORK / "continuous" / "status.json")
    current_benchmark = live.get("matched_training_baseline", {}).get("native_contract", {}).get("benchmark_sha256")
    if (not pin or json.loads(pin[0]) != contract or contract["baseline_id"] != "section-11"
            or contract["legacy_contract"]["pitch_preference"] != LIMIT
            or current_benchmark != benchmark_sha
            or contract["basis"] != "pavana-airfoil-camber-bernstein-v1"
            or bounds.tolist() != [7500, 11250, 2000, 2000]):
        raise RuntimeError("Expanded search is missing the expected shape contract")
    return PathSpec(directory, bounds, "trials", contract["basis"])


def verified_goal(benchmark_sha):
    """Use only Master Research's completed independent benchmark receipt."""
    view = read(MASTER / "status.json")
    if view.get("state") != "goal_met" or not view.get("verified_goal_receipt"):
        return False
    expected = (MASTER / "verified_goal.json").resolve(strict=True)
    supplied = Path(view["verified_goal_receipt"]).resolve(strict=True)
    if supplied != expected:
        raise RuntimeError("Master Research supplied an unexpected goal receipt path")
    evidence = read(expected)["independent_benchmark_evidence"]
    if (evidence.get("classification") != "independently_replayed_simulation_benchmark_pass"
            or evidence.get("passed_simulation_benchmark") is not True
            or evidence.get("benchmark_version") != "simulation-1.0.0"
            or evidence.get("benchmark_sha256") != benchmark_sha
            or not re.fullmatch(r"MK-II-[ABC]-[0-9]{7,}", evidence.get("job_id", ""))
            or not re.fullmatch(r"[a-f0-9]{64}", evidence.get("candidate_sha256", ""))):
        raise RuntimeError("Master Research's goal receipt does not match the active benchmark")
    return True


def measured(db, table):
    """Collect exact matched native evidence and every key the solver already knows."""
    if table == "queue":
        rows = db.execute(
            "SELECT candidate_key,max_ratio,json_extract(comparison,'$.max_extra_abs_cmy') "
            "FROM queue WHERE state='matched' AND max_ratio IS NOT NULL ORDER BY ordinal"
        )
        samples = [(tuple(map(int, key.split(","))), drag, pitch) for key, drag, pitch in rows]
        seen = {tuple(map(int, key.split(","))) for key, in db.execute("SELECT candidate_key FROM queue")}
    else:
        rows = db.execute(
            "SELECT fore,aft,mid,reflex,score,pitch FROM trials "
            "WHERE state='matched' AND score IS NOT NULL ORDER BY rowid"
        )
        samples = [(tuple(row[:4]), row[4], row[5]) for row in rows]
        seen = {tuple(row) for row in db.execute("SELECT fore,aft,mid,reflex FROM trials")}
    return [row for row in samples if row[1] is not None and row[2] is not None
            and np.isfinite(row[1:]).all()], seen


def propose(samples, seen, bounds, count, *, spanwise, salt=0, pitch_limit=LIMIT):
    """Propose measured drag challengers. A None pitch limit disables wing screening."""
    if count < 1 or not samples:
        return []
    x = np.asarray([row[0] for row in samples], dtype=float) / bounds
    observations = np.asarray([row[1:] for row in samples], dtype=float)
    drag, pitch = observations.T
    rng = np.random.default_rng(713701 + len(seen) + salt)
    low_drag = np.argsort(drag)
    if pitch_limit is None:
        low_pitch = np.empty(0, dtype=np.int64)
        feasible = low_drag
        balance = low_drag
    else:
        low_pitch = np.lexsort((drag, pitch))
        feasible = np.flatnonzero(pitch <= pitch_limit)
        balance = feasible[np.argsort(drag[feasible])] if len(feasible) else low_pitch
    anchor = x[balance[0]]
    chosen = []
    unavailable = set(seen)

    def add(raw, origin):
        if len(chosen) == count:
            return
        q = tuple(int(v) for v in np.rint(np.clip(raw, -INTERIOR, INTERIOR) * bounds))
        if q in unavailable or (not spanwise and not (q[2] or q[3])):
            return
        unavailable.add(q)
        chosen.append((q, origin))

    previous_guidance = len(seen) - len(samples)
    # A matched neutral solve anchors the six-control restoration branch. Halving
    # aft kink camber on the best measured pitch point gives a controlled test.
    if spanwise and not len(feasible):
        for factor in (.5, 0., -.5):
            recovery = anchor.copy()
            recovery[3] *= factor
            size_before = len(chosen)
            add(recovery, "aft_kink_pitch_recovery")
            if len(chosen) > size_before:
                break
        add(np.zeros(len(bounds)), "neutral_pitch_reference")

    # Include early archived designs, measured leaders and diverse
    # history. Dense samples around the old drag incumbent cannot dominate.
    spread = np.linspace(0, len(x) - 1, min(len(x), 288), dtype=int)
    indices = np.unique(np.r_[spread, low_pitch[:28], low_drag[:24], balance[:32],
                               np.arange(max(0, len(x) - 96), len(x))])
    points = x[indices]
    values = observations[indices]
    elite = x[np.unique(np.r_[balance[:4], low_pitch[:3], low_drag[:2]])]
    pools = [rng.uniform(-.88, .88, (256, len(bounds)))]
    for point in elite:
        for radius in (.045, .14, .33):
            pools.append(point + rng.normal(0., radius, (32, len(bounds))))
    # Mix across measured leaders in coupled controls.
    mix = rng.uniform(.08, .92, (104, 1))
    partner = low_drag[min(len(low_drag) - 1, 7)] if pitch_limit is None else low_drag[0]
    pools.append(mix * anchor + (1. - mix) * x[partner]
                 + rng.normal(0., .11, (104, len(bounds))))
    pool = np.clip(np.vstack(pools), -INTERIOR, INTERIOR)

    squared = np.square(pool[:, None] - points[None, :]).sum(axis=2)
    k = min(len(points), 8)
    neighbors = np.argpartition(squared, k - 1, axis=1)[:, :k]
    local_squared = np.take_along_axis(squared, neighbors, axis=1)
    weights = 1. / np.square(local_squared + .012)
    prediction = (weights[:, :, None] * values[neighbors]).sum(axis=1) / weights.sum(axis=1)[:, None]
    predicted_drag, predicted_pitch = prediction.T
    distance = np.sqrt(local_squared.min(axis=1))
    center_distance = np.linalg.norm(pool - anchor, axis=1)
    if pitch_limit is None:
        choices = (
            ("drag_search", predicted_drag + .012 * distance),
            ("best_drag_refinement", predicted_drag + .008 * center_distance),
            ("interior_exploration", np.abs(distance - .24) + .06 * predicted_drag),
        )
    else:
        excess = np.maximum(predicted_pitch - pitch_limit, 0.)
        choices = (
            ("constrained_drag", predicted_drag + 6. * excess + .012 * distance),
            ("pitch_restoration", 4. * excess + .18 * predicted_drag + .008 * center_distance),
            ("interior_exploration", np.abs(distance - .24) + 3. * excess + .06 * predicted_drag),
        )
    while len(chosen) < count:
        origin, utility = choices[(previous_guidance + len(chosen)) % len(choices)]
        ranked = utility.copy()
        if chosen:
            prior = np.asarray([row[0] for row in chosen], dtype=float) / bounds
            separation = np.linalg.norm(pool[:, None] - prior[None, :], axis=2).min(axis=1)
            ranked += .25 * np.maximum(.12 - separation, 0.)
        start = len(chosen)
        for index in np.argsort(ranked, kind="stable"):
            add(pool[index], origin)
            if len(chosen) > start:
                break
        if len(chosen) == start:
            break
    return chosen


def budget(db, table):
    if table == "queue":
        counts = dict(db.execute("SELECT state,count(*) FROM queue WHERE state IN ('pending','running','retry') GROUP BY state"))
        return max(0, 3 - counts.get("pending", 0)) if counts.get("running", 0) == 1 else 0
    counts = dict(db.execute("SELECT state,count(*) FROM trials WHERE state IN ('queued','running') GROUP BY state"))
    # The worker only plans another batch when its queue is empty. Wait for a
    # live batch, then append at most four rows so the 8 slots operate as before.
    return 4 if counts.get("queued", 0) in (1, 2, 3, 4) and counts.get("running", 0) else 0


def enqueue(db, lane, spec, options):
    inserted = []
    db.execute("BEGIN IMMEDIATE")
    with db:
        allowance = budget(db, spec.table)
        generation = (db.execute("SELECT max(generation) FROM trials").fetchone()[0]
                      if lane == "expanded" and allowance else None)
        for controls, source in options[:allowance]:
            if lane == "wing":
                design_id = ",".join(map(str, controls))
                result = db.execute(
                    "INSERT OR IGNORE INTO queue(candidate_key,offsets,origin,updated_utc) VALUES(?,?,?,?)",
                    (design_id, json.dumps([v / QUANTA for v in controls]),
                     "pavana_pitch_guided:" + source, utc()),
                )
            else:
                design_id = "shape-" + identity([spec.basis, *controls])[:18]
                result = db.execute(
                    "INSERT OR IGNORE INTO trials(fore,aft,mid,reflex,id,generation,state)"
                    " VALUES(?,?,?,?,?,?,'queued')", (*controls, design_id, generation),
                )
            if result.rowcount:
                inserted.append({"id": design_id, "reason": source, "offsets": [v / QUANTA for v in controls]})
    return inserted


def run_lane(lane, benchmark_sha, *, dry_run):
    if lane == "legacy":
        from .a71_gs_ed import feed

        return feed(benchmark_sha, dry_run=dry_run)
    directory = WORK / ("wing_3d/continuous" if lane == "wing" else "shape_search")
    database = directory / "search.sqlite3"
    view = read(directory / "status.json")
    phase = view.get("phase")
    desired = "native_solver_active" if lane == "wing" else "searching"
    if (directory / "STOP").exists() or phase != desired:
        return {"phase": "waiting_for_live_worker", "worker_phase": phase}
    updated = datetime.fromisoformat(view["updated_utc"])
    if not 0 <= (datetime.now(timezone.utc) - updated).total_seconds() <= 90:
        return {"phase": "waiting_for_worker_heartbeat", "worker_phase": phase}
    with closing(connect(database)) as db:
        spec = live_config(db, lane, directory, benchmark_sha)
        allowed = budget(db, spec.table)
        if not allowed and not dry_run:
            return {"phase": "waiting_for_queue_window", "worker_pid": view["pid"]}
        samples, known = measured(db, spec.table)
    options = propose(samples, known, spec.bounds, 4 if dry_run else allowed, spanwise=(lane == "wing"))
    report = {"phase": "proposal_preview" if dry_run else "waiting_for_queue_window",
              "worker_pid": view["pid"], "available_pending_slots": allowed,
              "native_observations": len(samples),
              "pitch_compliant_observations": sum(row[2] <= LIMIT for row in samples),
              "best_measured_pitch": min((row[2] for row in samples), default=None)}
    if dry_run:
        report["proposals"] = [{"offsets": [v / QUANTA for v in row], "reason": reason}
                               for row, reason in options]
        return report
    if options and not (directory / "STOP").exists() and not verified_goal(benchmark_sha):
        with closing(connect(database, writable=True)) as db:
            live_config(db, lane, directory, benchmark_sha)
            inserted = enqueue(db, lane, spec, options)
        if inserted:
            report.update(phase="pending_native_solver", inserted=inserted)
    return report


def snapshot(benchmark_sha, previous, *, dry_run, lanes=LANES):
    status = {"schema": REVISION, "updated_utc": utc(), "pid": os.getpid(),
              "benchmark_sha256": benchmark_sha, "pitch_preference": LIMIT,
              "extra_solver_slots": 0, "lanes": {}}
    try:
        completed = verified_goal(benchmark_sha)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        return {**status, "phase": "waiting_for_master_receipt", "reason": str(error)}
    if completed:
        return {**status, "phase": "verified_goal_met"}
    free = shutil.disk_usage(WORK).free
    if free < MIN_FREE and not dry_run:
        return {**status, "phase": "waiting_for_disk", "free_disk_gib": round(free / 1024**3, 2)}
    status["phase"] = "preview" if dry_run else "guiding_existing_trials"
    for lane in lanes:
        try:
            outcome = run_lane(lane, benchmark_sha, dry_run=dry_run)
        except (OSError, ValueError, RuntimeError, KeyError, sqlite3.Error) as error:
            outcome = {"phase": "waiting_for_worker", "reason": str(error)}
        prior = previous.get("lanes", {}).get(lane, {})
        if outcome.get("inserted"):
            outcome["last_enqueue"] = {"at": utc(), "designs": outcome["inserted"]}
        elif prior.get("last_enqueue"):
            outcome["last_enqueue"] = prior["last_enqueue"]
        status["lanes"][lane] = outcome
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Preview proposals without touching either queue.")
    mode.add_argument("--once", action="store_true", help="Feed both current queues once.")
    mode.add_argument("--watch", action="store_true", help="Feed running workers until Master Research verifies success.")
    parser.add_argument("--lane", choices=LANES, action="append")
    args = parser.parse_args(argv)
    benchmark_sha = digest(BENCHMARK)
    previous = {}
    while True:
        if not args.dry_run and (STATE / "STOP").exists():
            break
        # Live benchmark edits cannot silently change the preference or pass goal.
        if digest(BENCHMARK) != benchmark_sha:
            raise RuntimeError("The frozen aircraft benchmark changed during pitch guidance")
        view = snapshot(benchmark_sha, previous, dry_run=args.dry_run, lanes=args.lane or LANES)
        if not args.dry_run:
            try:
                save(STATE / "status.json", view)
            except PermissionError:
                # The next poll retries publication without repeating a queued candidate.
                pass
        if not args.watch or view["phase"] != previous.get("phase") or any(
            value.get("inserted") for value in view["lanes"].values()
        ):
            print(json.dumps(view, allow_nan=False), flush=True)
        if not args.watch or view["phase"] == "verified_goal_met":
            break
        previous = view
        time.sleep(8)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
