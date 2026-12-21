"""Run and checkpoint a local A-71 matched-lift camber search on Windows."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import replace
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import sys
import time

import numpy as np

from ps.core import VSP, digest, identity, legacy, read
from . import vspaero_airfoil_optimize_native as native
from . import vspaero_airfoil_study as study
from .native_case_storage import native_case_root
from .auxiliary_drag_policy import AUXILIARY_SOURCE, drag_stage_active, sample_integer_trials
from .wing_search_reference import (build_reference, checked_document, matched_training_baseline, number,
                                    offset_vector, training_drag_comparison, validated_row, verified_case)
from .wing_search_resources import PHYSICAL_LIMIT_BYTES, physical_memory, use_normal_windows_priority


STATE = study.WORK / "airfoil_tandem/continuous"
PRIOR = study.WORK / "airfoil_tandem/vspaero_optimum/native/summary.json"
LIMITS = np.array([.0075, .01125])
RESOLUTION = 1_000_000
REVIEW_EVERY = 4
PITCH_PREFERENCE = .005
PAPER_MODULE = "integrations.airfoil_paper_benchmark"
QWEN_MODULE = "integrations.airfoil_continuous_qwen"
MAX_SOLVER_THREADS = 48
HOST_HEADROOM_BYTES = 2_000_000_000
AIRFOIL_START_BYTES = 400_000_000
ADVISOR_PAIR_START_BYTES = 6_000_000_000
NATIVE_PROCESS_TIMEOUT_S = 240
TRAINING_REPLAY = native.OUTPUT.parent / "training-matched/summary.json"


def utc():
    return datetime.now(timezone.utc).isoformat()


def key(offsets):
    return tuple(map(int, np.round(np.asarray(offsets) * RESOLUTION)))


def init_database(path, contract):
    from contextlib import closing

    with closing(sqlite3.connect(path, timeout=30)) as conn:
        conn.executescript("""
            PRAGMA journal_mode = WAL;
            CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS trials (
                fore INTEGER NOT NULL,
                aft INTEGER NOT NULL,
                id TEXT NOT NULL,
                generation INTEGER NOT NULL,
                source TEXT NOT NULL,
                state TEXT NOT NULL,
                score REAL,
                pitch REAL,
                result TEXT,
                PRIMARY KEY (fore, aft)
            );
            CREATE INDEX IF NOT EXISTS trial_state_score ON trials(state, score);
        """)
        declared = json.dumps(contract, sort_keys=True, allow_nan=False)
        saved = conn.execute("SELECT value FROM metadata WHERE name = 'contract'").fetchone()
        if saved and saved[0] != declared:
            raise RuntimeError("Existing search checkpoint belongs to a different engineering contract")
        with conn:
            conn.execute("INSERT OR IGNORE INTO metadata VALUES ('contract', ?)", (declared,))
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def points_summary(record):
    points = record["matched_points"]
    return {
        "id": record["id"],
        "status": record["status"],
        "solver_threads": record.get("solver_threads", 2),
        "offsets": [record[name] for name in native.PARAMETERS],
        "points": [{k: point[k] for k in ("target_cl", "status", "actual_cl", "cl_error",
                                         "alpha_deg", "cdiw", "cmy", "receipt_path", "error")
                    if k in point} for point in points],
        "sweep": record["sweep"]["path"],
        "error": record["sweep"].get("error"),
    }


def measured(record, baseline):
    if record["status"] != "matched" or any(p["status"] != "matched" for p in record["points"]):
        return None, None
    if len(record["points"]) != len(native.TARGETS):
        raise ValueError("A completed trial has an incomplete lift profile")
    ratios, moments = [], []
    for point, ref, target in zip(record["points"], baseline["points"], native.TARGETS, strict=True):
        if (point["target_cl"] != target or ref["target_cl"] != target
                or abs(point["actual_cl"] - target) > native.LIFT_TOLERANCE or point["cdiw"] <= 0):
            raise ValueError("A completed trial differs from the matched-lift contract")
        ratios.append(point["cdiw"] / ref["cdiw"])
        moments.append(abs(point["cmy"]) - abs(ref["cmy"]))
    return float(np.mean(ratios)), float(max(moments))


def verify_receipt(point):
    folder = Path(point["receipt_path"])
    receipt = read(folder / "result.json")
    if (receipt["status"] != "accepted" or set(receipt["files"]) != set(native.REPLAY_ARTIFACTS)
            or any(digest(folder / name) != value for name, value in receipt["files"].items())):
        raise ValueError(f"Original matched-lift evidence changed at {folder}")
    row, = receipt["rows"]
    if row["outputs"] != [point["actual_cl"], point["cdiw"], point["cmy"]]:
        raise ValueError(f"Original matched-lift measured values changed at {folder}")


def bootstrap(conn, lineage):
    document = read(PRIOR)
    if (document["lineage"] != lineage or tuple(document["targets_cl"]) != native.TARGETS
            or document["mesh"] != list(study.GRID) or document["lift_tolerance"] != native.LIFT_TOLERANCE):
        raise RuntimeError("Original native benchmark does not match the continuous solver settings")
    baseline = points_summary(document["baseline"])
    if baseline["status"] != "matched" or measured(baseline, baseline) != (1., 0.):
        raise RuntimeError("Original native baseline has invalid matched lift evidence")
    for point in baseline["points"]:
        verify_receipt(point)
    if conn.execute("SELECT 1 FROM trials WHERE source = 'prior-native' LIMIT 1").fetchone():
        return baseline
    seeds = []
    for row in document["candidates"]:
        record = points_summary(row)
        if record["status"] == "matched":
            for point in record["points"]:
                verify_receipt(point)
            score, pitch = measured(record, baseline)
            seeds.append((*key(record["offsets"]), record["id"], 0, "prior-native", "matched",
                          score, pitch, json.dumps(record, allow_nan=False)))
    with conn:
        conn.executemany("INSERT OR IGNORE INTO trials VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", seeds)
    return baseline


def top(conn, pitch=False):
    query = "SELECT * FROM trials WHERE state = 'matched'"
    if pitch:
        query += " AND pitch <= ?"
    result = conn.execute(query + " ORDER BY score, id LIMIT 1", (PITCH_PREFERENCE,) if pitch else ()).fetchone()
    if result:
        record = json.loads(result["result"])
        return {**record, "source": result["source"], "generation": result["generation"],
                "mean_drag_ratio": result["score"], "mean_drag_improvement_percent": 100 * (1 - result["score"]),
                "max_extra_abs_cmy": result["pitch"]}
    return None


def forecast(records, pool):
    """Local radial-basis posterior fit on actual matched-lift results."""
    offsets = np.array([(row["fore"], row["aft"]) for row in records]) / RESOLUTION / LIMITS
    outcomes = np.array([(row["score"], row["pitch"]) for row in records])
    separation = np.square(offsets[:, None] - offsets[None]).sum(2)
    kernel = np.exp(-separation / .18)
    center = outcomes.mean(0)
    coeff = np.linalg.solve(kernel + .002 * np.eye(len(kernel)), outcomes - center)
    delta = np.square(pool[:, None] - offsets[None]).sum(2)
    prediction = center + np.exp(-delta / .18) @ coeff
    return prediction, np.sqrt(delta.min(1))


def fit_rows(conn):
    common = "SELECT fore, aft, score, pitch FROM trials WHERE state = 'matched'"
    recent = conn.execute(common + " ORDER BY generation DESC, id LIMIT 144")
    leaders = conn.execute(common + " ORDER BY score, id LIMIT 36")
    balanced = conn.execute(common + " AND pitch <= ? ORDER BY score, id LIMIT 32", (PITCH_PREFERENCE,))
    return list({(row["fore"], row["aft"]): row for group in (recent, leaders, balanced) for row in group}.values())


def plan_auxiliary(conn, generation, workers):
    offsets = sample_integer_trials(conn, "fore,aft", LIMITS, RESOLUTION, generation, workers + 1, "legacy")
    jobs = [(fore, aft, "wing-" + identity([fore, aft])[:14], generation, AUXILIARY_SOURCE, "queued")
            for fore, aft in offsets if (fore, aft) != (0, 0)][:workers]
    with conn:
        conn.executemany("INSERT INTO trials(fore,aft,id,generation,source,state) VALUES (?,?,?,?,?,?)", jobs)
    return jobs


def plan(conn, generation, workers, focus):
    rng = np.random.default_rng(np.random.SeedSequence([710012, generation]))
    leaders = [item for item in (top(conn), top(conn, pitch=True)) if item]
    anchors = np.array([row["offsets"] for row in leaders]) / LIMITS
    local = [anchor + rng.normal(size=(160, 2)) * step for anchor in anchors for step in (.025, .085, .22)]
    corners = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1], [1, 0], [0, 1]])
    options = np.clip(np.concatenate([rng.uniform(-1., 1., (320, 2)), corners, *local]), -1., 1.) * LIMITS
    pool = {key(row): "native-guided" for row in options}
    seen = {tuple(row) for row in conn.execute("SELECT fore, aft FROM trials")}
    keys = [coords for coords in pool if coords != (0, 0) and coords not in seen]
    if not keys:
        return []
    normalized = np.array(keys) / RESOLUTION / LIMITS
    predictions, distances = forecast(fit_rows(conn), normalized)
    drag, pitch = predictions.T
    estimated_pitch_cost = .5 * np.maximum(pitch - PITCH_PREFERENCE, 0.)
    utilities = {"drag": drag - .009 * distances, "pitch": drag + estimated_pitch_cost - .01 * distances,
                 "explore": -distances}
    priorities = [focus, "drag", "pitch", "explore", focus, "drag", "pitch", "explore"]
    chosen = []
    for slot in range(workers):
        role = priorities[slot % len(priorities)]
        penalties = 0. if not chosen else .045 * np.maximum(
            .09 - np.linalg.norm(normalized[:, None] - normalized[chosen][None], axis=2).min(1), 0.)
        utility = utilities[role] + penalties
        utility[chosen] = np.inf
        index = int(np.argmin(utility))
        if not np.isfinite(utility[index]):
            index = next((i for i in np.argsort(utilities["drag"]) if i not in chosen), None)
        if index is None:
            break
        chosen.append(index)
    jobs = []
    for i in chosen:
        fore, aft = keys[i]
        run_id = "wing-" + identity([fore, aft])[:14]
        jobs.append((fore, aft, run_id, generation, pool[keys[i]], "queued"))
    with conn:
        conn.executemany("INSERT INTO trials(fore,aft,id,generation,source,state) VALUES (?,?,?,?,?,?)", jobs)
    return jobs


def paper_status(state_dir):
    if importlib.util.find_spec(PAPER_MODULE) is None:
        return {"passed": False, "phase": "pending_reproduction",
                "blocker": "Exact published comparison and matched held-out evidence are pending"}
    from .airfoil_paper_benchmark import status

    return status(state_dir)


def primary_model(batch):
    return "standard" if (batch - 1) // REVIEW_EVERY % 2 == 0 else "abliterated"


def review(engine, state_dir, batch, best, moment, *, allow_pair):
    if importlib.util.find_spec(QWEN_MODULE) is None:
        return ()
    from .airfoil_continuous_qwen import review as advise

    facts = [{"run_id": row["id"], "field": metric, "value": row[metric]}
             for row in (best, moment) if row
             for metric in ("mean_drag_improvement_percent", "max_extra_abs_cmy")]
    deduplicated = list({(fact["run_id"], fact["field"]): fact for fact in facts}.values())
    if not deduplicated:
        return ()
    primary = primary_model(batch)
    other = "abliterated" if primary == "standard" else "standard"
    models = (primary, other) if allow_pair else (primary,)
    return tuple(engine.submit(advise, state_dir, {"batch": batch, "facts": deduplicated, "model": model})
                 for model in models)


def load_matched_training_baseline(contract, native_reference):
    """Verify the measured reference independently of the original search score."""
    try:
        baseline = matched_training_baseline(build_reference(fixed_angle_archives=()))
        declared = baseline["native_contract"]
        lineage = contract["lineage"]
        if (declared["reference"] != native_reference or declared["mesh"] != contract["mesh"]
                or declared["target_cl"] != contract["lift_targets"]
                or declared["lift_tolerance"] != contract["lift_tolerance"]
                or declared["wake"] != {"nodes": contract["wake_nodes"], "iterations": contract["wake_iterations"],
                                         "relaxation": contract["wake_relaxation"]}
                or declared["model_sha256"] != lineage["model_sha256"]
                or declared["reference_deck_sha256"] != lineage["ref_sha256"]
                or declared["vspscript_sha256"] != lineage["vspscript_sha256"]
                or declared["vspaero_sha256"] != lineage["vspaero_sha256"]):
            raise ValueError("The archived training baseline and active native solver have different contracts")
        return baseline
    except (OSError, KeyError, TypeError, ValueError) as error:
        return {"schema": "pavana-matched-training-baseline-v1", "status": "unavailable", "reason": str(error)}


def replay_point(point, declared, proposal, cohort, lineage, solver_threads):
    folder = Path(point["receipt_path"]).resolve()
    if not any(folder.is_relative_to(root.resolve()) for root in (native.OUTPUT, TRAINING_REPLAY.parent)):
        raise ValueError("Training replay receipt is outside its native evidence folders")
    receipt, sha, version, threads = verified_case(folder)
    alpha = number(point["alpha_deg"], "matched training angle")
    drag = number(point["cdiw"], "matched training drag")
    lift = number(point["actual_cl"], "matched training lift")
    if (point["status"] != "matched" or abs(lift - point["target_cl"]) > declared["lift_tolerance"] or drag <= 0
            or version != declared["solver_version"] or threads not in (1, 2)
            or (solver_threads is not None and threads != solver_threads)
            or receipt.get("requested_angles_deg") != [alpha]):
        raise ValueError("Training replay point has incompatible lift, solver, or convergence evidence")
    ref = declared["reference"]
    expected_script = study.script(ref, cohort, angles=(alpha,), solver_threads=threads)
    expected_id = identity({**lineage, "section": proposal.tolist(), "script": expected_script})
    if receipt["id"] != expected_id:
        raise ValueError("Training replay point does not bind the declared geometry and solver settings")
    native.verify_inputs(folder / "point.vspaero", ref, (alpha,), cohort)
    study.geometry_readback(folder, proposal, cohort)
    validated_row(receipt, [ref["MachStart"], alpha, ref["ReCref"]], [lift, drag, point["cmy"]])
    return {"target_cl": point["target_cl"], "actual_cl": lift, "cdiw": drag,
            "case_id": expected_id, "native_receipt_sha256": sha}


def complete_training_replay(replay, sha, fallback, contract):
    from .airfoil_training_replay import TRAINING_DATASET, TRAINING_MANIFEST, training_geometry_map, verified_setup

    declared = fallback["native_contract"]
    lineage = contract["lineage"]
    if (replay["schema"] != "pavana-native-airfoil-training-replay-v1" or replay["phase"] != "complete"
            or replay["lineage"] != lineage or replay["reference"] != declared["reference"]
            or replay["targets_cl"] != contract["lift_targets"] or replay["mesh"] != contract["mesh"]
            or replay["lift_tolerance"] != contract["lift_tolerance"]
            or replay["wake_max_iterations"] != contract["wake_iterations"]
            or replay["wake_nodes"] != contract["wake_nodes"] or replay["wake_relaxation"] != contract["wake_relaxation"]):
        raise ValueError("Completed training replay has a different native contract")
    for name, path in (("training_dataset", TRAINING_DATASET), ("training_manifest", TRAINING_MANIFEST)):
        if Path(replay[f"{name}_path"]).resolve() != path.resolve() or replay[f"{name}_sha256"] != digest(path):
            raise ValueError(f"Completed training replay does not match the installed {name}")
    training = training_geometry_map()
    _, _, base = verified_setup(training)
    rows = replay["ranked"]
    ids = [row["training_geometry_id"] for row in rows]
    if (not training or len(ids) != len(training) or set(ids) != set(training)
            or replay["expected_geometry_count"] != len(training) or replay["matched_geometry_count"] != len(training)
            or replay["pending"] or replay["failed"] or replay["active_geometry_ids"] or replay["leader"] not in rows):
        raise ValueError("Completed replay does not cover every verified training geometry exactly once")
    cohort = study.THIN
    verified_rows = []
    for row in rows:
        geometry_id = row["training_geometry_id"]
        expected = training[geometry_id]
        offsets = tuple(number(row[key], "training camber offset") for key in native.PARAMETERS)
        points = row["matched_points"]
        if (row["status"] != "matched" or offsets != tuple(expected["offsets"])
                or row["training_manifest_ordinal"] != expected["training_manifest_ordinal"]
                or row["training_folds"] != expected["training_folds"]
                or [point["target_cl"] for point in points] != contract["lift_targets"]):
            raise ValueError("Training replay evidence does not match its installed training geometry")
        proposal = study.perturb(base, *offsets, cohort)
        verified = [replay_point(point, declared, proposal, cohort, lineage, row.get("solver_threads"))
                    for point in points]
        mean_cdiw = math.fsum(point["cdiw"] for point in verified) / len(verified)
        verified_rows.append((mean_cdiw, geometry_id, row["id"], offsets, verified))
    mean, geometry_id, name, offsets, points = min(verified_rows)
    evidence = {"status": "verified", "summary_path": str(TRAINING_REPLAY), "summary_sha256": sha,
                "matched_training_geometries": len(training), "best_candidate_id": name, "best_geometry_id": geometry_id,
                "best_mean_cdiw": mean}
    if mean >= fallback["mean_cdiw"]:
        return {**fallback, "exhaustive_training_replay": evidence}
    return {**fallback, "candidate_id": name, "geometry_id": geometry_id, "offsets": offset_vector(offsets),
            "points": points, "mean_cdiw": mean, "ranked_geometries": len(training),
            "source": {"archive": str(TRAINING_DATASET), "archive_sha256": replay["training_dataset_sha256"],
                       "manifest": str(TRAINING_MANIFEST), "manifest_sha256": replay["training_manifest_sha256"],
                       "acquisition_source": str(TRAINING_REPLAY), "acquisition_source_sha256": sha},
            "exhaustive_training_replay": evidence}


def refresh_training_baseline(fallback, contract, previous_signature):
    """Reload a closed replay receipt while leaving historical scores and solver gates pinned."""
    try:
        stat = TRAINING_REPLAY.stat()
        signature = (stat.st_mtime_ns, stat.st_size)
    except FileNotFoundError:
        return (fallback if previous_signature is not None else None), None
    except OSError:
        return None, previous_signature
    if signature == previous_signature:
        return None, signature
    try:
        replay, sha = checked_document(TRAINING_REPLAY)
        if replay["phase"] != "complete":
            return {**fallback, "exhaustive_training_replay": {"status": replay["phase"]}}, signature
        if not fallback.get("candidate_id"):
            return fallback, signature
        return complete_training_replay(replay, sha, fallback, contract), signature
    except PermissionError:
        return None, previous_signature
    except (ImportError, OSError, TypeError, KeyError, ValueError) as error:
        return {**fallback, "exhaustive_training_replay": {"status": "unverified", "reason": str(error)}}, signature


def publish(conn, state_dir, phase, paper, focus, current=(), note=None, *, worker_count, solver_threads,
            resources=None, advisor_requests=0, training_baseline=None, native_output_root=None, auxiliary=False):
    from runner import save

    counters = {row["state"]: row["count"] for row in conn.execute(
        "SELECT state, COUNT(*) AS count FROM trials WHERE source != 'prior-native' GROUP BY state"
    )}
    data = {"phase": phase, "pid": os.getpid(), "updated_utc": utc(), "new_trials": counters,
            "worker_count": worker_count, "solver_threads": solver_threads,
            "active": list(current), "best_drag": top(conn), "best_moment_tradeoff": top(conn, pitch=True),
            "next_focus": focus, "paper_benchmark": paper}
    if training_baseline is not None:
        data["matched_training_baseline"] = training_baseline
        if training_baseline.get("candidate_id") and data["best_drag"]:
            data["best_vs_training_baseline"] = training_drag_comparison(data["best_drag"]["points"], training_baseline)
    if note:
        data["note"] = note
    if resources is not None:
        data["resources"] = resources
    data["advisor_requests"] = advisor_requests
    if auxiliary:
        data["acquisition"] = AUXILIARY_SOURCE
    if native_output_root is not None:
        data["native_output_root"] = str(native_output_root)
    save(state_dir / "status.json", data)


def evaluate(job, base, ref, cohort, lineage, *, solver_threads=2):
    fore, aft, run_id, _, _, _ = job
    for retry in range(3):
        try:
            raw = native.evaluate(run_id, (fore / RESOLUTION, aft / RESOLUTION), base, ref, cohort,
                                  native.TARGETS, lineage, NATIVE_PROCESS_TIMEOUT_S, solver_threads=solver_threads)
            result = points_summary(raw)
            if result["status"] == "matched":
                return result
            errors = [result["error"], *(point.get("error") for point in result["points"])]
            if not any(item and "access" in item.lower() for item in errors):
                return result
        except OSError as error:
            result = {"id": run_id, "status": "native_failed", "offsets": [fore / RESOLUTION, aft / RESOLUTION],
                      "points": [], "error": str(error)}
        time.sleep(1.5 * (retry + 1))
    return result


def store_result(conn, task, job, baseline):
    fore, aft, run_id, _, _, _ = job
    try:
        result = task.result()
        score, pitch = measured(result, baseline)
    except Exception as error:
        result = {"id": run_id, "status": "native_failed", "error": str(error)}
        score, pitch = None, None
    with conn:
        conn.execute("UPDATE trials SET state=?, score=?, pitch=?, result=? WHERE fore=? AND aft=?",
                     (result["status"], score, pitch, json.dumps(result, allow_nan=False), fore, aft))
    print(f"{utc()} {run_id} {result['status']} drag_ratio={score}", flush=True)


def queued(conn, pending, workers, *, auxiliary=False):
    active = {job[2] for job in pending.values()}
    clause = " AND source=?" if auxiliary else ""
    args = (AUXILIARY_SOURCE, len(active) + workers) if auxiliary else (len(active) + workers,)
    rows = conn.execute("SELECT fore,aft,id,generation,source,state FROM trials "
                        f"WHERE state='queued'{clause} ORDER BY generation,id LIMIT ?", args)
    return [tuple(row) for row in rows if row["id"] not in active]


def latest_review(directory):
    receipts = sorted((directory / "qwen").glob("batch-*.json"), reverse=True)
    valid = []
    for path in receipts[:8]:
        try:
            receipt = read(path)
        except (OSError, ValueError):
            continue
        batch = receipt.get("batch")
        if (type(batch) is int and batch > 0 and receipt.get("status") == "reviewed"
                and receipt.get("focus") in {"drag", "pitch", "explore"}):
            valid.append((batch, receipt.get("model") == primary_model(batch), receipt["focus"]))
    return max(valid)[2] if valid else "explore"


def worker_target(path, previous, solver_threads):
    """Reload the configured concurrency after an atomic settings update."""
    try:
        config = read(path)
    except FileNotFoundError:
        return previous, None
    except (ValueError, OSError) as error:
        return previous, f"Keeping the last valid worker target: {error}"
    if not isinstance(config, dict) or config.get("solver_threads") != solver_threads:
        return previous, "Solver thread changes need a drained restart"
    workers = config.get("workers")
    if type(workers) is not int or not 1 <= workers <= MAX_SOLVER_THREADS // solver_threads:
        return previous, "Keeping the last valid worker target after an invalid resource setting"
    return workers, None


def admission(worker_count, running, advisory_requests=0):
    try:
        total, available = physical_memory()
        used = total - available
        error = None
    except (OSError, ValueError) as failure:
        used, error = None, str(failure)
    advisor_reserve = advisory_requests * ADVISOR_PAIR_START_BYTES // 2
    remaining = 0 if used is None else max(0, PHYSICAL_LIMIT_BYTES - HOST_HEADROOM_BYTES - used - advisor_reserve)
    startup_slots = remaining // AIRFOIL_START_BYTES
    new_workers = max(0, min(worker_count - running, startup_slots))
    return new_workers, {
        "physical_used_bytes": used, "physical_limit_bytes": PHYSICAL_LIMIT_BYTES,
        "host_headroom_bytes": HOST_HEADROOM_BYTES, "startup_reserve_per_case_bytes": AIRFOIL_START_BYTES,
        "new_starts_allowed": new_workers, "memory_probe_error": error,
        "startup_headroom_bytes": remaining, "active_advisor_reserve_bytes": advisor_reserve,
    }


def performance_cpu_mask(cpu_sets, allowed):
    """Select the highest-performance class on a hybrid single-group host."""
    classes = {}
    offset = 0
    while offset < len(cpu_sets):
        if len(cpu_sets) - offset < 8:
            raise ValueError("Truncated Windows CPU-set header")
        size, kind = struct.unpack_from("<II", cpu_sets, offset)
        if not 8 <= size <= len(cpu_sets) - offset:
            raise ValueError("Invalid Windows CPU-set record size")
        if kind == 0:
            if size < 20:
                raise ValueError("Truncated Windows CPU-set record")
            group, index = struct.unpack_from("<HB", cpu_sets, offset + 12)
            efficiency = cpu_sets[offset + 18]
            if group != 0:
                return allowed
            bit = (1 << index) & allowed
            if bit:
                classes[efficiency] = classes.get(efficiency, 0) | bit
        offset += size
    return classes[max(classes)] if len(classes) > 1 else allowed


def use_performance_windows_cores():
    """Apply an inheritable affinity to just the native airfoil worker tree."""
    import ctypes
    from ctypes import wintypes

    system = ctypes.WinDLL("kernel32", use_last_error=True)
    system.GetCurrentProcess.restype = wintypes.HANDLE
    get_sets = system.GetSystemCpuSetInformation
    get_sets.argtypes = (ctypes.c_void_p, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG),
                         wintypes.HANDLE, wintypes.ULONG)
    get_sets.restype = wintypes.BOOL
    get_affinity = system.GetProcessAffinityMask
    get_affinity.argtypes = (wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t))
    get_affinity.restype = wintypes.BOOL
    set_affinity = system.SetProcessAffinityMask
    set_affinity.argtypes = (wintypes.HANDLE, ctypes.c_size_t)
    set_affinity.restype = wintypes.BOOL
    handle = system.GetCurrentProcess()
    needed = wintypes.ULONG()
    get_sets(None, 0, ctypes.byref(needed), handle, 0)
    if not needed.value:
        raise ctypes.WinError(ctypes.get_last_error())
    sets = ctypes.create_string_buffer(needed.value)
    if not get_sets(sets, len(sets), ctypes.byref(needed), handle, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    allowed, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
    if not get_affinity(handle, ctypes.byref(allowed), ctypes.byref(system_mask)):
        raise ctypes.WinError(ctypes.get_last_error())
    mask = performance_cpu_mask(sets.raw[:needed.value], allowed.value)
    if mask != allowed.value and not set_affinity(handle, mask):
        raise ctypes.WinError(ctypes.get_last_error())
    return mask


def run(args):
    from contextlib import closing
    from runner import save

    directory = args.state_dir.resolve()
    auxiliary = drag_stage_active()
    cohort = replace(study.THIN, directory=native_case_root(directory))
    cohort.directory.mkdir(parents=True, exist_ok=True)
    lineage = {"model_sha256": digest(study.MODEL), "ref_sha256": digest(study.REFERENCE),
               "vspscript_sha256": digest(VSP / "vspscript.exe"), "vspaero_sha256": digest(VSP / "vspaero.exe")}
    contract = {"version": 1, "lineage": lineage, "lift_targets": list(native.TARGETS),
                "mesh": list(study.GRID), "wake_nodes": study.WAKE_NODES, "wake_iterations": cohort.wake_iterations,
                "wake_relaxation": cohort.wake_relaxation, "lift_tolerance": native.LIFT_TOLERANCE,
                "offset_limits": LIMITS.tolist(), "pitch_preference": PITCH_PREFERENCE}
    base = study.section(study.curves(study.wing_node(study.MODEL)[0])[study.STATION], study.X)
    ref = study.references()
    with study.lock(replace(cohort, directory=directory)), closing(init_database(directory / "search.sqlite3", contract)) as conn:
        save(directory / "contract.json", contract)
        baseline = bootstrap(conn, lineage)
        training_baseline = load_matched_training_baseline(contract, ref)
        effective_training_baseline, replay_signature = training_baseline, None
        focus, review_tasks = ("drag" if auxiliary else latest_review(directory)), ()
        generation = conn.execute("SELECT COALESCE(MAX(generation), 0) FROM trials").fetchone()[0]
        pending = {}
        dispatched_once = False
        worker_count = args.workers
        executor_slots = MAX_SOLVER_THREADS // args.solver_threads if args.resource_file else args.workers
        with ThreadPoolExecutor(max_workers=executor_slots) as pool, ThreadPoolExecutor(max_workers=2) as advisory:
            while True:
                refreshed, replay_signature = refresh_training_baseline(training_baseline, contract, replay_signature)
                if refreshed is not None:
                    effective_training_baseline = refreshed
                paper = paper_status(directory)
                phase, note = "searching", None
                if args.resource_file is not None:
                    worker_count, note = worker_target(args.resource_file, worker_count, args.solver_threads)
                active_reviews = sum(not task.done() for task in review_tasks)
                available, resources = admission(worker_count, len(pending), active_reviews)
                if (directory / "STOP").exists():
                    phase = "paused"
                elif paper.get("passed") is True:
                    phase = "success"
                elif args.once and dispatched_once:
                    phase = "checkpointed"
                elif shutil.disk_usage(directory).free < args.minimum_free_gib * 1024 ** 3:
                    phase, note = "waiting_for_disk", "Free disk is below the configured reserve"
                elif available == 0 and len(pending) < worker_count:
                    phase, note = "waiting_for_memory", "Native starts held for shared workstation memory"

                if review_tasks and all(task.done() for task in review_tasks):
                    for task in review_tasks:
                        try:
                            outcome = task.result()
                        except Exception as error:
                            print(f"Qwen review deferred: {error}", flush=True)
                            continue
                        if outcome and outcome.get("status") == "reviewed" and outcome.get("focus") in {"drag", "pitch", "explore"}:
                            focus = outcome["focus"]
                            break
                    review_tasks = ()
                selected_output = native_case_root(directory)
                if selected_output != cohort.directory:
                    cohort = replace(cohort, directory=selected_output)
                if phase == "searching" and available:
                    jobs = queued(conn, pending, worker_count, auxiliary=auxiliary)
                    review_due = False
                    if not jobs:
                        generation += 1
                        if auxiliary:
                            jobs = plan_auxiliary(conn, generation, worker_count)
                        else:
                            if generation % REVIEW_EVERY == 1:
                                review_due = not review_tasks
                            jobs = plan(conn, generation, worker_count, focus)
                    available, resources = admission(worker_count, len(pending), active_reviews)
                    admitted = jobs[:available]
                    uncommitted = resources["startup_headroom_bytes"] - len(admitted) * AIRFOIL_START_BYTES
                    if review_due and uncommitted >= ADVISOR_PAIR_START_BYTES // 2:
                        review_tasks = review(advisory, directory, generation, top(conn), top(conn, pitch=True),
                                              allow_pair=uncommitted >= ADVISOR_PAIR_START_BYTES)
                    for job in admitted:
                        pending[pool.submit(evaluate, job, base, ref, cohort, lineage,
                                            solver_threads=args.solver_threads)] = job
                        dispatched_once = True
                    if not jobs and not pending:
                        phase = "waiting_for_proposals"
                    elif not admitted and not available:
                        phase, note = "waiting_for_memory", "Native starts held for shared workstation memory"

                shown_phase = "draining" if pending and phase != "searching" else phase
                try:
                    publish(conn, directory, shown_phase, paper, focus, (job[2] for job in pending.values()), note,
                            worker_count=worker_count, solver_threads=args.solver_threads,
                            resources=resources, advisor_requests=sum(not task.done() for task in review_tasks),
                            training_baseline=effective_training_baseline,
                            native_output_root=cohort.directory, auxiliary=auxiliary)
                except PermissionError as error:
                    # A blocked status snapshot must not abandon the SQLite checkpoint or active solves.
                    print(f"Airfoil status publication will retry: {error}", file=sys.stderr)
                    if phase == "success" and not pending:
                        time.sleep(5)
                        continue
                if not pending:
                    if phase in {"paused", "success", "checkpointed"}:
                        return
                    time.sleep(30 if phase in {"waiting_for_disk", "waiting_for_memory"} else 10)
                    continue
                completed, _ = wait(tuple(pending), timeout=12, return_when=FIRST_COMPLETED)
                for task in completed:
                    store_result(conn, task, pending.pop(task), baseline)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, default=STATE)
    parser.add_argument("--workers", type=int, choices=range(1, MAX_SOLVER_THREADS + 1), default=8)
    parser.add_argument("--solver-threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--resource-file", type=Path, help="Reload the worker target from a local JSON file")
    parser.add_argument("--normal-priority", action="store_true", help="Use ordinary Windows scheduling for this lane")
    parser.add_argument("--performance-cores", action="store_true",
                        help="Use the Windows host's performance cores for this worker and native subprocesses")
    parser.add_argument("--minimum-free-gib", type=float, default=24.)
    parser.add_argument("--once", action="store_true", help="Finish one batch and checkpoint")
    args = parser.parse_args(argv)
    if not np.isfinite(args.minimum_free_gib) or args.minimum_free_gib < 1:
        parser.error("Free disk reserve must be finite and at least 1 GiB")
    if args.workers * args.solver_threads > MAX_SOLVER_THREADS:
        parser.error("Requested workers and per-case solver threads exceed the workstation limit")
    if not args.state_dir.resolve().is_relative_to(STATE.parent.resolve()):
        parser.error("Use a dedicated state directory in the local airfoil research workspace")
    if args.normal_priority and os.name == "nt":
        use_normal_windows_priority()
    if args.performance_cores and os.name == "nt":
        print(f"Native airfoil processor affinity: {use_performance_windows_cores():#x}", flush=True)
    legacy()
    run(args)


if __name__ == "__main__":
    main()
