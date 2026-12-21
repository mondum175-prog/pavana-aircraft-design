"""Coordinate A-71 aerodynamic search and independent aircraft trim checks."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import time

import numpy as np

from ps.core import ROOT, digest, identity, legacy, utc
from . import a71_pitch_search as guide
from . import airfoil_shape_geometry as geometry
from . import airfoil_shape_search as expanded
from . import airfoil_viscous_research as viscous
from . import pitching_moment_contract as policy
from . import published_airfoil_reference as literature
from .a71_dispatch import STATE as AIRCRAFT_STATE, lease, live_pid, read_state, save
from .seagate_offload import MIN_SSD_FREE, SEAGATE_VOLUME, WindowsFiles, ensure_tree
from .wing_search_reference import training_drag_comparison
from .wing_search_resources import PHYSICAL_LIMIT_BYTES, STARTUP_RESERVE_BYTES, physical_memory

STATE = ROOT / "artifacts" / "pitching_moment"
AIRCRAFT_INTAKE = STATE / "aircraft-intake.json"
DRIVE = viscous.DRIVE
WORK = DRIVE / "PAVANA-Archive" / "Research" / "PAVANA-Pitching-20261208"
STUDY_SUMMARY = WORK / "study_summary.json"
LEGACY = expanded.original.STATE
EXPANDED_DB = expanded.STATE / "search.sqlite3"
RESEARCH_SLOTS = 10
PRODUCTION_SLOTS = 30
PHYSICAL_LIMIT = RESEARCH_SLOTS + PRODUCTION_SLOTS
RESEARCH = (
    ("Published reference", "Verify the public airfoil in the same native A-71 wing test."),
    ("Constraint sensitivity", "Replay archived candidates under the experimental constraints."),
    ("Cruise aerodynamic optimization", "Independent SU2 replay of a measured low-drag airfoil."),
    ("Takeoff aerodynamic assessment", "Sectional high-lift diagnostic. Aircraft takeoff conditions and trim are pending."),
    ("Landing aerodynamic assessment", "Candidate-specific landing deck, flap state and landing mass are required."),
    ("Drag and pitching-moment Pareto frontier", "Construct the frontier from measured, matched-lift results."),
    ("Center of gravity and static margin", "Candidate-bound CG envelope, neutral point and stability derivatives are required."),
    ("Stabilizer and elevator authority", "Candidate tail/elevator effectiveness, deflection stops and downwash are required."),
    ("Aircraft trim and total drag", "Candidate-bound trimmed polars, loads, propulsion moments and drag buildup are required."),
    ("Independent validation", "Run the published profile and A-71 candidates on the same refined SU2 cruise mesh protocol."),
)
OFFLINE = {2, 6}
BLOCKED = {5, 7, 8, 9}
HANDOFF_METRICS = (
    "best_feasible_cd", "best_feasible_l_over_d", "best_feasible_cm", "aircraft_cd",
    "mission_fuel_kg", "reward", "rom_validation", "cfd_validation",
)
NATIVE_STATES = ("native_observed", "screen_pass", "pitch_rejected")


def open_queue(path):
    db = sqlite3.connect(path, timeout=15)
    db.row_factory = sqlite3.Row
    db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS slots(
            role TEXT NOT NULL CHECK(role IN ('research','production')),
            number INTEGER NOT NULL,
            PRIMARY KEY(role, number)
        );
        CREATE TABLE IF NOT EXISTS jobs(
            id TEXT PRIMARY KEY, ordinal INTEGER NOT NULL UNIQUE,
            role TEXT NOT NULL, slot INTEGER NOT NULL,
            spec TEXT NOT NULL, state TEXT NOT NULL,
            result TEXT, shared INTEGER NOT NULL DEFAULT 0, attempt INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY(role,slot) REFERENCES slots(role,number)
        );
        CREATE TABLE IF NOT EXISTS recovered_dispatches(
            id TEXT PRIMARY KEY, result TEXT NOT NULL, recovery_utc TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS pins(name TEXT PRIMARY KEY, digest TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS policy_migrations(
            old_digest TEXT NOT NULL, new_digest TEXT PRIMARY KEY, adopted_utc TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS drag_comparisons(
            job_id TEXT NOT NULL REFERENCES jobs(id), reference_sha256 TEXT NOT NULL,
            drag_ratio REAL NOT NULL, improves_everywhere INTEGER NOT NULL,
            PRIMARY KEY(job_id, reference_sha256)
        );
        CREATE INDEX IF NOT EXISTS pm_job_queue ON jobs(role,state,ordinal);
    """)
    db.execute("PRAGMA foreign_keys=ON")
    allocation = [(role, slot) for role, n in (("research", RESEARCH_SLOTS), ("production", PRODUCTION_SLOTS))
                  for slot in range(1, n + 1)]
    with db:
        if "attempt" not in {row[1] for row in db.execute("PRAGMA table_info(jobs)")}:
            db.execute("ALTER TABLE jobs ADD COLUMN attempt INTEGER NOT NULL DEFAULT 0")
        interrupted = db.execute("SELECT id,result FROM jobs WHERE attempt=0 AND state='failed' AND ("
                                 "json_extract(result,'$.error')=? OR (role='research' "
                                 "AND json_extract(result,'$.blocker') IN (?,?)))",
                                 ("ModuleNotFoundError: No module named 'runner'", "Viscous research is paused",
                                  "SU2 reached its per-attempt time limit or a project pause")).fetchall()
        for row in interrupted:
            db.execute("INSERT OR IGNORE INTO recovered_dispatches VALUES(?,?,?)", (row["id"], row["result"], utc()))
            db.execute("UPDATE jobs SET state='queued',result=NULL,shared=0 WHERE id=?", (row["id"],))
        db.executemany("INSERT OR IGNORE INTO slots VALUES(?,?)", allocation)
        actual = sorted((row["role"], row["number"]) for row in db.execute("SELECT role,number FROM slots"))
        if actual != sorted(allocation):
            raise RuntimeError("The existing campaign has a different logical worker allocation")
        db.execute("UPDATE jobs SET state='queued' WHERE state='running'")
    return db


def bind(db, pin, baseline=None):
    expected = {"native": identity(pin), "full_aircraft": digest(guide.BENCHMARK),
                "research_protocol": digest(policy.CONFIG_PATH), "section_template": digest(viscous.TEMPLATE)}
    stored = dict(db.execute("SELECT name,digest FROM pins"))
    if baseline is not None:
        expected["published_drag_reference"] = baseline["reference_sha256"]
        if "published_drag_reference" in stored and stored["published_drag_reference"] != baseline["reference_sha256"]:
            raise RuntimeError("The pinned published drag reference changed")
        stored.pop("published_drag_reference", None)
    protocol = {key: value for key, value in expected.items() if key != "published_drag_reference"}
    with db:
        if stored and stored != protocol:
            previous = {**protocol, "research_protocol": digest(policy.LEGACY_CONFIG_PATH)}
            if stored != previous:
                raise RuntimeError("Campaign checkpoint differs from the current pinned contracts")
            db.execute("INSERT INTO policy_migrations VALUES (?,?,?)",
                       (previous["research_protocol"], expected["research_protocol"], utc()))
            db.execute("UPDATE pins SET digest=? WHERE name='research_protocol'", (expected["research_protocol"],))
        db.executemany("INSERT OR IGNORE INTO pins VALUES (?,?)", expected.items())
    return expected


def work_root():
    actual = WindowsFiles().volume(DRIVE)
    if actual.casefold() != SEAGATE_VOLUME.casefold():
        raise RuntimeError("The registered Seagate volume is unavailable")
    return ensure_tree(DRIVE, WORK, create=True)


def archivable_section(item, alpha=None):
    selected = viscous.verified_section(item)
    selected["section"] = str(selected["section"])
    if alpha is not None:
        selected["initial_cruise_alpha_deg"] = alpha
    return selected


def research_plan(reference):
    baseline = {"candidate": reference["candidate_id"], "section": str(reference["section_path"]),
                "section_sha256": reference["section_sha256"]}
    snapshot = read_state(expanded.STATE / "status.json", {})
    candidate = archivable_section(snapshot["best_drag"], -1.24)
    jobs = [
        (1, {"work": "native_baseline", "reference_sha256": reference["reference_sha256"]}),
        (3, {"work": "section", "candidate": candidate, "point": "cruise", "scale": 1., "method": "F"}),
        (4, {"work": "section", "candidate": baseline, "point": "high-lift", "scale": 1., "method": "A",
             "mesh_revision": viscous.CLOSED_TAIL_MESH_REVISION}),
        (10, {"work": "section", "candidate": baseline, "point": "cruise", "scale": .8, "method": "A",
              "mesh_revision": viscous.CLOSED_TAIL_MESH_REVISION}),
        (10, {"work": "section", "candidate": candidate, "point": "cruise", "scale": .8, "method": "F"}),
    ]
    return jobs


def enqueue(db, specifications):
    with db:
        ordinal = db.execute("SELECT coalesce(max(ordinal),0) FROM jobs").fetchone()[0]
        for role, slot, spec in specifications:
            ordinal += 1
            identifier = "pm-" + identity([role, spec])[:25]
            db.execute("INSERT OR IGNORE INTO jobs(id,ordinal,role,slot,spec,state) VALUES(?,?,?,?,?,'queued')",
                       (identifier, ordinal, role, slot, json.dumps(spec, allow_nan=False)))


def seed_production(db, work, baseline, stock, contract):
    active_slots = {row[0] for row in db.execute(
        "SELECT DISTINCT slot FROM jobs WHERE role='production' AND state IN ('queued','running')"
    )}
    idle = [slot for slot in range(1, PRODUCTION_SLOTS + 1) if slot not in active_slots]
    if len(idle) < PRODUCTION_SLOTS // 3:
        return
    with closing(guide.connect(EXPANDED_DB)) as history:
        known = {tuple(row) for row in history.execute("SELECT fore,aft,mid,reflex FROM trials")}
        samples = []
        for *coordinates, raw, pitch in history.execute(
            "SELECT fore,aft,mid,reflex,result,pitch FROM trials WHERE state='matched' AND result IS NOT NULL"
        ):
            comparison = training_drag_comparison(json.loads(raw).get("points"), baseline)
            if comparison is not None and pitch is not None and math.isfinite(pitch):
                samples.append((tuple(coordinates), 1 - comparison["mean_improvement_percent"] / 100, pitch))
    for row in db.execute(
        "SELECT job.spec,job.result,comparison.drag_ratio FROM jobs AS job LEFT JOIN drag_comparisons AS comparison "
        "ON comparison.job_id=job.id AND comparison.reference_sha256=? WHERE job.role='production'",
        (baseline["reference_sha256"],),
    ):
        coordinates = tuple(json.loads(row["spec"])["controls"])
        known.add(coordinates)
        result = json.loads(row["result"] or "{}")
        if row["drag_ratio"] is not None:
            samples.append((coordinates, row["drag_ratio"], result["pitch_delta"]))
    for packet in policy.read_validated(work / "shared-evidence.sqlite3", policy=contract):
        record = packet["record"]
        candidate = record["result"].get("native_candidate", {})
        offsets = candidate.get("offsets", [])
        if len(offsets) != len(expanded.LIMITS) or not all(type(x) in (int, float) and math.isfinite(x) for x in offsets):
            continue
        if np.any(np.abs(offsets) > expanded.LIMITS):
            continue
        screen = policy.screen_native(candidate, stock, policy=contract)
        if screen["status"] != "matched":
            continue
        for point in candidate["points"]:
            expanded.original.verify_receipt(point)
        geometries = {digest(Path(point["receipt_path"]) / "section.dat") for point in candidate["points"]}
        if geometries != {record["candidate_sha256"]}:
            continue
        comparison = training_drag_comparison(candidate["points"], baseline)
        if comparison is not None:
            coordinates = expanded.original.key(offsets)
            known.add(coordinates)
            samples.append((coordinates, 1 - comparison["mean_improvement_percent"] / 100,
                            screen["max_extra_abs_cmy"]))
    if not samples:
        raise RuntimeError("No matched native observations on the pinned solver geometry")
    bounds = np.rint(expanded.LIMITS * expanded.RESOLUTION).astype(np.int64)
    options = guide.propose(samples, known, bounds, len(idle), spanwise=False, pitch_limit=None)
    if len(options) != len(idle):
        raise RuntimeError("The existing proposal method could not refill the idle logical slots")
    enqueue(db, (("production", slot, {"work": "native", "controls": coordinates, "origin": reason})
                 for slot, (coordinates, reason) in zip(idle, options, strict=True)))


def run_job(row, work, base, ref, baseline, stock, pin, contract):
    spec = json.loads(row["spec"])
    identifier = row["id"]
    raw_dir = work / "case-results"
    raw_dir.mkdir(exist_ok=True)
    if spec["work"] == "native_baseline":
        evidence = {"stock": stock, "published_reference": baseline, "native_contract": pin["legacy_contract"]}
        return "observed", evidence, {"scope": "evidence_audit", "method": "E", "candidate_sha256": None}

    if spec["work"] == "section":
        candidate = dict(spec["candidate"])
        candidate["section"] = Path(candidate["section"])
        if digest(candidate["section"]) != candidate["section_sha256"]:
            raise RuntimeError("Section geometry changed after job admission")
        target = viscous.COMPUTATIONAL_POINTS[spec["point"]]
        raw_store = work / "viscous"
        raw_store.mkdir(exist_ok=True)
        result = viscous.evaluate(raw_store, candidate, spec["point"], target, mesh_scale=spec["scale"],
                                  mesh_revision=spec.get("mesh_revision"), resume_interrupted=True)
        if result is None:
            key_data = {"revision": viscous.REVISION, "sha256": candidate["section_sha256"], "point": target}
            if spec["scale"] != 1.:
                key_data["mesh_scale"] = spec["scale"]
            if spec.get("mesh_revision"):
                key_data["mesh_revision"] = spec["mesh_revision"]
            result = read_state(raw_store / "a71-sections" / identity(key_data) / spec["point"] / "result.json")
            if result is None:
                raise RuntimeError("The viscous adapter returned no auditable receipt")
        code = "observed" if result["status"] == "section_screen_met" else "failed"
        if code == "observed":
            for name, fingerprint in result["files"].items():
                if digest(Path(result["path"]) / name) != fingerprint:
                    raise RuntimeError("SU2 artifact changed after the solve")
        return code, result, {"scope": "section_2d", "method": spec["method"],
                              "candidate_sha256": candidate["section_sha256"]}

    cohort = replace(expanded.study.THIN, directory=work / "native")
    cohort.directory.mkdir(exist_ok=True)
    controls = np.asarray(spec["controls"]) / expanded.RESOLUTION
    result = geometry.evaluate(identifier, controls, base, ref, cohort, pin["legacy_contract"]["lineage"],
                               timeout=expanded.original.NATIVE_PROCESS_TIMEOUT_S, solver_threads=1)
    metadata = {"scope": "native_isolated_wing", "method": "E",
                "candidate_sha256": identity([pin["geometry_source_sha256"], spec["controls"]])}
    if result["status"] != "matched":
        return "failed", result, metadata
    for point in result["points"]:
        expanded.original.verify_receipt(point)
    materialized = {digest(Path(point["receipt_path"]) / "section.dat") for point in result["points"]}
    if len(materialized) != 1:
        raise RuntimeError("Native matched points do not share one materialized section")
    metadata["candidate_sha256"] = materialized.pop()
    screen = policy.screen_native(result, stock, policy=contract)
    drag = training_drag_comparison(result["points"], baseline)
    if drag is None or screen["status"] != "matched":
        raise RuntimeError("Native candidate lacks matched drag and pitching-moment evidence")
    verdict = "native_observed"
    metrics = {"status": verdict, "drag_ratio": 1 - drag["mean_improvement_percent"] / 100,
               "drag_reference_id": baseline["candidate_id"], "drag_reference_sha256": baseline["reference_sha256"],
               "pitch_delta": screen["max_extra_abs_cmy"],
               "mean_cdiw": math.fsum(point["cdiw"] for point in result["points"]) / len(result["points"]),
               "matches_all_lifts": True, "drag_lower_at_every_point": drag["improves_at_all_lift_points"],
               "native_screen": screen, "full_aircraft_feasible": False, "measured": result,
               "full_aircraft_trim_status": "requires_candidate_bound_evidence"}
    return verdict, metrics, metadata


def case_receipt(row, work):
    suffix = f"-attempt-{row['attempt']}" if row["attempt"] else ""
    return work / "case-results" / f"{row['id']}{suffix}.json"


def finish(db, row, future, work):
    try:
        verdict, result, metadata = future.result()
    except Exception as exc:
        verdict = "failed"
        result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                  "input": json.loads(row["spec"])}
        metadata = {"scope": "evidence_audit", "method": "E" if row["role"] == "production" else "A",
                    "candidate_sha256": None}
    result_path = case_receipt(row, work)
    save(result_path, {"id": row["id"], "verdict": verdict, "metadata": metadata, "result": result})
    with db:
        db.execute("UPDATE jobs SET state=?,result=? WHERE id=?",
                   (verdict, json.dumps(result, allow_nan=False), row["id"]))
    print(f"{utc()} {row['role']} slot {row['slot']} {row['id']} {verdict}", flush=True)


def commit_evidence(db, work, benchmark_sha):
    for row in db.execute("SELECT id,role,slot,state,attempt FROM jobs WHERE result IS NOT NULL AND shared=0 ORDER BY ordinal").fetchall():
        source = case_receipt(row, work)
        fingerprint = digest(source)
        raw = read_state(source)
        if raw["id"] != row["id"] or raw["verdict"] != row["state"] or digest(source) != fingerprint:
            raise RuntimeError("Campaign receipt differs from its completed job")
        status = ("failed" if row["state"] == "failed" else
                  "provisional" if row["state"] == "pitch_rejected" else "observed")
        assignment = RESEARCH[row["slot"] - 1][0] if row["role"] == "research" else f"Native solver slot {row['slot']}"
        policy.store_record(work / "shared-evidence.sqlite3", {
            "run_id": row["id"], "assignment": assignment, "group": row["role"],
            "status": status, "benchmark_sha256": benchmark_sha,
            "source": {"path": str(source), "sha256": fingerprint},
            "result": raw["result"], **raw["metadata"],
        })
        with db:
            db.execute("UPDATE jobs SET shared=1 WHERE id=?", (row["id"],))


def external_jobs():
    fleet = read_state(ROOT.parent / "Pristine_Skies_Fleet/runs/iterative_v1/status.json", {}) or {}
    aircraft = read_state(ROOT / "artifacts/a71_native_dispatch/status.json", {}) or {}
    now = datetime.now(timezone.utc)

    def fresh(status):
        try:
            return 0 <= (now - datetime.fromisoformat(status["updated_utc"])).total_seconds() < 180
        except (KeyError, TypeError, ValueError):
            return False

    count = 0
    if fleet.get("status") == "running" and fresh(fleet):
        count = sum(live_pid(item.get("pid")) for item in fleet.get("active", ()))
    return count + int(aircraft.get("phase") == "native_solver_active"
                       and fresh(aircraft) and live_pid(aircraft.get("child_pid")))


def resources(work, pending, physical_limit):
    total, available = physical_memory()
    disk = shutil.disk_usage(work).free
    state_disk = shutil.disk_usage(STATE).free
    used = total - available
    outside = external_jobs()
    cpu = os.cpu_count() or 1
    # Wing and section solves use one thread each. Full-aircraft jobs use two.
    cpu_available = max(0, cpu - 1 - 2 * outside)
    memory_slots = max(0, (PHYSICAL_LIMIT_BYTES - used) // STARTUP_RESERVE_BYTES)
    limit = min(physical_limit, cpu_available, memory_slots)
    same_volume = WindowsFiles().volume(DRIVE).casefold() == SEAGATE_VOLUME.casefold()
    disk_ok = same_volume and disk >= MIN_SSD_FREE and state_disk >= expanded.MINIMUM_FREE
    old_lanes = (LEGACY, expanded.STATE, LEGACY.parent / "wing_3d/continuous", viscous.STORE)
    exclusive = all((directory / "STOP").is_file() for directory in old_lanes)
    admitted = max(0, limit - pending) if disk_ok and exclusive else 0
    return admitted, {"physical_active": pending, "physical_limit": limit, "configured_physical_limit": physical_limit,
                      "external_full_aircraft_solves": outside, "cpu_logical": cpu,
                      "cpu_solver_slots": cpu_available, "memory_used_bytes": used,
                      "memory_limit_bytes": PHYSICAL_LIMIT_BYTES, "free_disk_bytes": disk,
                      "state_free_disk_bytes": state_disk, "disk_admission_ok": disk_ok,
                      "legacy_airfoil_dispatchers_paused": exclusive, "gpu_used_by_campaign": False}


def statistics(db, role, blocked):
    states = dict(db.execute("SELECT state,count(*) FROM jobs WHERE role=? GROUP BY state", (role,)))
    audits = db.execute("SELECT count(*) FROM jobs WHERE role=? AND state='observed' "
                        "AND json_extract(spec,'$.work')='native_baseline'", (role,)).fetchone()[0]
    converged = sum(states.get(code, 0) for code in ("observed", *NATIVE_STATES)) - audits
    return {"logical": RESEARCH_SLOTS if role == "research" else PRODUCTION_SLOTS,
            "active": states.get("running", 0),
            "completed": audits + converged + states.get("failed", 0), "converged": converged,
            "completed_receipt_audits": audits,
            "recovered_dispatch_errors": (db.execute("SELECT count(*) FROM recovered_dispatches").fetchone()[0]
                                          if role == "production" else 0),
            "failed": states.get("failed", 0), "queued": states.get("queued", 0), "blocked": blocked}


def compare_completed_jobs(db, baseline):
    """Score native measurements against the exact current reference, preserving original receipts."""
    reference_sha = baseline["reference_sha256"]
    jobs = db.execute(
        "SELECT job.id,job.result FROM jobs AS job WHERE job.role='production' AND job.state IN (?,?,?) "
        "AND NOT EXISTS (SELECT 1 FROM drag_comparisons AS c WHERE c.job_id=job.id AND c.reference_sha256=?)",
        (*NATIVE_STATES, reference_sha),
    ).fetchall()
    with db:
        for job in jobs:
            result = json.loads(job["result"])
            comparison = training_drag_comparison(result["measured"]["points"], baseline)
            if comparison is None:
                raise RuntimeError(f"Matched native evidence cannot be scored for {job['id']}")
            db.execute("INSERT INTO drag_comparisons VALUES (?,?,?,?)", (
                job["id"], reference_sha, 1 - comparison["mean_improvement_percent"] / 100,
                int(comparison["improves_at_all_lift_points"]),
            ))


def best_native(db, baseline, *, improves_everywhere=False):
    return db.execute(
        "SELECT job.*,comparison.drag_ratio AS current_drag_ratio,comparison.improves_everywhere "
        "FROM drag_comparisons AS comparison JOIN jobs AS job ON job.id=comparison.job_id "
        "WHERE comparison.reference_sha256=? AND (?=0 OR comparison.improves_everywhere=1) "
        "ORDER BY comparison.drag_ratio,job.ordinal LIMIT 1",
        (baseline["reference_sha256"], int(improves_everywhere)),
    ).fetchone()


def publish(db, work, phase, machine, pins, contract, baseline):
    study_summary = read_state(STUDY_SUMMARY, {}) or {}
    operations = []
    for slot, (name, detail) in enumerate(RESEARCH, 1):
        states = {r[0] for r in db.execute("SELECT state FROM jobs WHERE role='research' AND slot=?", (slot,))}
        status = ("blocked" if slot in BLOCKED else "running" if "running" in states else
                  "queued" if "queued" in states else "observed" if "observed" in states else
                  "failed" if "failed" in states else "available" if slot in OFFLINE and study_summary else "waiting")
        operations.append({"slot": slot, "name": name, "status": status, "detail": detail})
    best_row = best_native(db, baseline)
    best = json.loads(best_row["result"]) if best_row else {}
    research = statistics(db, "research", sum(row["status"] == "blocked" for row in operations))
    production = statistics(db, "production", 0)
    validated = policy.read_validated(work / "shared-evidence.sqlite3", policy=contract)
    intake = read_state(AIRCRAFT_INTAKE, {}) or {}
    dispatch = read_state(AIRCRAFT_STATE / "status.json", {}) or {}
    published = "published_drag_reference" in pins
    view = {"schema": "pavana-pitching-campaign-status-v1", "updated_utc": utc(), "pid": os.getpid(), "phase": phase,
            "allocation": {"research": research, "production": production}, "resources": machine,
            "benchmark": {"approved_limit": None, "proposed_limit": None, "wing_cap_enforced": False,
                          "policy": contract["schema"],
                          "aircraft_abs_cm_residual_lt": contract["aircraft_acceptance"]["absolute_cm_residual_lt"],
                          "validation_status": "candidate_bound_full_aircraft_trim_required",
                          "published_drag_reference_status": "active" if published else "awaiting_verified_replay",
                          "published_drag_reference": {key: baseline[key] for key in (
                              "candidate_id", "provenance", "reference_sha256", "mean_cdiw"
                          )} if published else None,
                          "aircraft_sha256": pins["full_aircraft"]},
            "aircraft_intake": {"candidate_id": intake.get("candidate_id"), "dispatch_phase": dispatch.get("phase")},
            "research": {"assignments": operations, "study_summary": study_summary.get("dashboard", {}),
                         "validated_shared_records": len(validated)},
            "metrics": {**dict.fromkeys(HANDOFF_METRICS),
                        "best_screen_cdiw": best.get("mean_cdiw"), "best_screen_pitch_delta": best.get("pitch_delta"),
                        "best_native_drag_ratio_to_published_reference": best_row["current_drag_ratio"]
                        if published and best_row else None,
                        "best_native_candidate_id": best_row["id"] if best_row else None,
                        "best_native_improves_at_all_lift_points": bool(best_row["improves_everywhere"])
                        if published and best_row else None,
                        "constraint_violation_rate": None},
            "production_method": "Native drag search with whole-aircraft trim required for acceptance",
            "scope": "Measured wing and section aerodynamics; full-aircraft results are evaluated separately."}
    save(STATE / "status.json", view, allow_busy=True)


def enqueue_confirmation(db, work, baseline):
    """Send a measured three-point drag improvement to independent SU2 research."""
    row = best_native(db, baseline, improves_everywhere=True)
    if row is not None:
        item = json.loads(row["result"])["measured"]
        point = item["points"][0]
        expanded.original.verify_receipt(point)
        section = (Path(point["receipt_path"]) / "section.dat").resolve(strict=True)
        if not section.is_relative_to((work / "native").resolve()):
            raise RuntimeError("New validation geometry is outside the native campaign workspace")
        candidate = {"candidate": item["id"], "section": str(section), "section_sha256": digest(section)}
        enqueue(db, [("research", 10, {"work": "section", "candidate": candidate,
                                       "point": "cruise", "scale": .8, "method": "E",
                                       "mesh_revision": viscous.CLOSED_TAIL_MESH_REVISION})])


def nominate_aircraft(db, work, contract, baseline):
    """Hold one receipt-bound candidate stable while the aircraft lane checks its trim."""
    previous = read_state(AIRCRAFT_INTAKE)
    if previous and previous.get("drag_reference_sha256") == baseline["reference_sha256"]:
        return
    row = best_native(db, baseline)
    if row is None or not row["shared"]:
        return
    receipt = case_receipt(row, work)
    checksum = digest(receipt)
    raw = read_state(receipt)
    if (raw["id"] != row["id"] or raw["verdict"] != row["state"] or digest(receipt) != checksum
            or raw["result"] != json.loads(row["result"])):
        raise RuntimeError("Aircraft intake requires the exact completed native receipt")
    if previous:
        save(work / "literature" / f"archived-aircraft-intake-{identity(previous)}.json", previous)
    save(AIRCRAFT_INTAKE, {
        "schema": "pavana-a71-aircraft-intake-v2", "policy": contract["schema"],
        "benchmark_sha256": contract["aircraft_benchmark_sha256"], "candidate_id": row["id"],
        "section_sha256": raw["metadata"]["candidate_sha256"], "receipt_path": str(receipt),
        "receipt_sha256": checksum, "drag_reference_sha256": baseline["reference_sha256"],
    })


def serve(physical_limit):
    with lease(STATE / "campaign.lock") as acquired:
        if not acquired:
            return
        if (STATE / "STOP").exists():
            return
        work = work_root()
        contract = policy.load_contract()
        pin, base, ref, legacy_baseline, stock = expanded.setup(LEGACY)
        baseline = {**legacy_baseline, "reference_sha256": identity(legacy_baseline)}
        reference_path = work / "literature" / literature.FILENAME
        with closing(open_queue(work / "queue.sqlite3")) as db, ThreadPoolExecutor(max_workers=physical_limit) as pool:
            published = reference_path.is_file()
            if published:
                baseline = literature.load_reference(work, pin)
            pins = bind(db, pin, baseline if published else None)
            with db:
                db.execute("UPDATE jobs SET state='archived' WHERE role='research' AND state='queued' "
                           "AND json_extract(spec,'$.candidate.candidate')='section-11'")
            if published:
                enqueue(db, (("research", slot, spec) for slot, spec in research_plan(baseline)))
            pending = {}
            while True:
                if not published and reference_path.is_file():
                    baseline = literature.load_reference(work, pin)
                    pins = bind(db, pin, baseline)
                    enqueue(db, (("research", slot, spec) for slot, spec in research_plan(baseline)))
                    published = True
                commit_evidence(db, work, pins["full_aircraft"])
                compare_completed_jobs(db, baseline)
                admitted, machine = resources(work, len(pending), physical_limit)
                stop = (STATE / "STOP").exists()
                if digest(guide.BENCHMARK) != pins["full_aircraft"] or digest(policy.CONFIG_PATH) != pins["research_protocol"]:
                    raise RuntimeError("Validated benchmark pin changed during campaign")
                if published and digest(reference_path) != pins["published_drag_reference"]:
                    raise RuntimeError("The validated published drag reference changed during campaign")
                if not stop and admitted:
                    seed_production(db, work, baseline, stock, contract)
                    if published:
                        enqueue_confirmation(db, work, baseline)
                    for role, group_limit in (("research", RESEARCH_SLOTS), ("production", PRODUCTION_SLOTS)):
                        active = sum(job["role"] == role for job in pending.values())
                        count = min(admitted, max(0, group_limit - active))
                        for row in db.execute("""SELECT job.* FROM jobs AS job
                            WHERE job.role=? AND job.state='queued' AND NOT EXISTS(
                                SELECT 1 FROM jobs AS other WHERE other.role=job.role AND other.slot=job.slot
                                AND (other.state='running' OR (other.state='queued' AND other.ordinal<job.ordinal))
                            ) ORDER BY job.ordinal LIMIT ?""", (role, count)).fetchall():
                            with db:
                                db.execute("UPDATE jobs SET state='running',attempt=attempt+1 WHERE id=?", (row["id"],))
                            row = db.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone()
                            job = pool.submit(run_job, row, work, base, ref, baseline, stock, pin, contract)
                            pending[job] = row
                            admitted -= 1
                if not stop and published:
                    nominate_aircraft(db, work, contract, baseline)
                machine["physical_active"] = len(pending)
                publish(db, work, "draining" if stop and pending else "paused" if stop else
                        "running" if pending else "waiting_for_resources", machine, pins, contract, baseline)
                if stop and not pending:
                    return
                if not pending:
                    time.sleep(4)
                    continue
                done, _ = wait(pending, timeout=4, return_when=FIRST_COMPLETED)
                for future in done:
                    finish(db, pending.pop(future), future, work)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-limit", type=int, choices=range(2, PHYSICAL_LIMIT + 1), default=PHYSICAL_LIMIT)
    parser.add_argument("--check", action="store_true", help="Verify pins and queue inputs without starting solvers")
    args = parser.parse_args(argv)
    legacy()
    from runner import history, save as native_save, screen, stop_tree

    if not all(callable(entry) for entry in (history, native_save, screen, stop_tree)):
        raise RuntimeError("Native compatibility runner is unavailable")
    if args.check:
        contract = policy.load_contract()
        pin, *_ = expanded.setup(LEGACY)
        work = work_root()
        baseline = literature.load_reference(work, pin) if (work / "literature" / literature.FILENAME).is_file() else None
        print(json.dumps({"native_baseline": baseline["candidate_id"] if baseline else None,
                          "published_reference_pending": baseline is None, "research_slots": len(RESEARCH),
                          "production_slots": PRODUCTION_SLOTS, "configured_physical_maximum": args.physical_limit,
                          "ready_research_jobs": len(research_plan(baseline)) if baseline else 0,
                          "policy": contract["schema"], "wing_cap_enforced": False,
                          "aircraft_benchmark_sha256": digest(guide.BENCHMARK)}, indent=2))
        return
    serve(args.physical_limit)


if __name__ == "__main__":
    main()

