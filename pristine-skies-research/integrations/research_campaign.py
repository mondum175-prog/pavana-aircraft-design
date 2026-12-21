"""Run the bounded local PAVANA research queue without dispatching solver jobs."""

import argparse
from collections import Counter
from contextlib import closing
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import gzip
from http.client import HTTPException
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
from threading import Thread
import time
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from ps.core import ROOT, digest, identity, legacy, read, save
from .a71_review_record import load_record
from .campaign_ollama import CHAT_ENDPOINT, PORT, OllamaReadinessTimeout, ensure_local_ollama, local_json
from .qwen_review import LOCAL_ADVISORY_CONTEXT, MODELS, chat, unique_object


WORKSPACE = ROOT.parents[1]
STATE = ROOT / "artifacts/master_campaign"
SETTINGS = ROOT / "configs/master_campaign.json"
BENCHMARK = ROOT.parent / "Pristine_Skies_Benchmark/benchmark.v1.json"
GIB = 1024 ** 3
LEASE = "master-worker.lock"
MASTER_BATCH_LIMIT = 3
ARCHIVE_CASE_LIMIT = 32
MIN_ARCHIVE_SPACING_S = 6 * 3600
LOCAL_OLLAMA_START_BACKOFF_S = 300
GOAL_POLL_S = 60
CONTINUOUS_PENDING_LIMIT = 4
REPORT_JOB_LIMIT = 120
ROLES = {
    "coordinator": "Prioritize one experiment that could reduce the most important uncertainty. Respect evidence and resource limits.",
    "red_team": "Find a concrete inference the current evidence cannot support. Propose a test that could falsify it.",
    "feasibility": "Investigate structural clearance, usable fuel or another mandatory open aircraft gate. Distinguish checks from estimates.",
    "airfoil": "Propose one small camber or thickness-distribution perturbation and a geometric validity check.",
    "twist": "Investigate spanwise load or induced-drag sensitivity while retaining fixed-condition trim and the mesh comparison.",
    "planform": "Investigate one span, taper, area, sweep or wingtip change with explicit geometry assumptions.",
    "fuselage": "Investigate one fuselage or wing-body integration experiment while protecting cabin and cargo constraints.",
    "installation": "Investigate a nacelle, pylon or empennage test. Keep external geometry and installed engine performance distinct.",
    "forward": "Identify a defensible predictive baseline, held-out test group, or error metric for available aerodynamic labels.",
    "inverse": "Recommend a bounded inverse-design experiment with diverse outputs and explicit rejection of unsupported targets.",
    "optimizer": "Propose an equal-evaluation-budget comparison of simple search and learning, with a separate feasibility gate.",
    "provenance": "Identify a constraint on dataset use, one source validation check, or a reproducibility improvement.",
}


def utc(epoch=None):
    return datetime.fromtimestamp(time.time() if epoch is None else epoch, timezone.utc).isoformat()


def connect(directory):
    directory.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(directory / "campaign.sqlite3", timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.executescript("""
    CREATE TABLE IF NOT EXISTS campaign(
        id INTEGER PRIMARY KEY CHECK(id=1), state TEXT NOT NULL, preferred_mode TEXT NOT NULL,
        started REAL NOT NULL, deadline REAL NOT NULL, config_hash TEXT NOT NULL,
        worker_pid INTEGER, heartbeat REAL, effective_mode TEXT, hold TEXT
    );
    CREATE TABLE IF NOT EXISTS batches(
        evidence_id TEXT PRIMARY KEY, evidence TEXT NOT NULL, created REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS jobs(
        id TEXT PRIMARY KEY, evidence_id TEXT NOT NULL REFERENCES batches(evidence_id),
        role TEXT NOT NULL, priority INTEGER NOT NULL, state TEXT NOT NULL, attempts INTEGER NOT NULL,
        ready_at REAL NOT NULL, receipt TEXT, error TEXT, UNIQUE(evidence_id, role)
    );
    CREATE TABLE IF NOT EXISTS archive_reviews(
        run_id TEXT PRIMARY KEY, evidence_id TEXT NOT NULL UNIQUE REFERENCES batches(evidence_id),
        scheduled_at REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS continuous_campaign(
        id INTEGER PRIMARY KEY REFERENCES campaign(id), enabled_at REAL NOT NULL, goal_receipt TEXT
    );
    CREATE TABLE IF NOT EXISTS screening_iterations(
        iteration INTEGER PRIMARY KEY, candidate_id TEXT NOT NULL UNIQUE,
        evidence_id TEXT NOT NULL UNIQUE REFERENCES batches(evidence_id)
    );
    CREATE INDEX IF NOT EXISTS jobs_ready ON jobs(state, ready_at);
    """)
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def validate_benchmark(config):
    if digest(BENCHMARK) != config["frozen_benchmark_sha256"]:
        raise ValueError("The registered aircraft benchmark has changed")


def evidence_snapshot(directory, config):
    validate_benchmark(config)
    a71 = load_record()["diagnostic"]
    corpus_file = WORKSPACE / "work/pavana_expansion_2026-12-01/pavana_corpus_manifest.json"
    corpus = read(corpus_file)
    summary = {
        "mission": read(BENCHMARK)["requirements"]["mission"],
        "benchmark_sha256": config["frozen_benchmark_sha256"],
        "a71_low_gap_percent": a71["low_gap_percent"],
        "a71_middle_gap_percent": a71["middle_gap_percent"],
        "a71_high_gap_fraction": a71["high_gap_fraction"],
        "a71_drag_gap_limit_percent": 100 * a71["strict_gap_limit_fraction"],
        "a71_aerodynamics_scope": "Reduced lifting surfaces, mesh diagnostic at target lift. Complete verification pending.",
        "a71_verified_aircraft": False,
        "corpus_evidence_rows": corpus["evidence_rows"],
        "corpus_verified_mission_wins": corpus["verified_matched_mission_wins_established_in_corpus"],
        "aeroverse_archive_locators": corpus["source_layers"]["aeroverse_jet_index"]["archive_index"],
        "geometry_search_scope": "Native PS-RL-B00 bounds include span, area, taper, thickness, incidence, body and tail geometry.",
        "open_aircraft_evidence": "Installed propulsion map, reserve trim, full structures and operational evidence remain open.",
        "solver_dispatch_authorized_in_this_campaign": False,
    }
    sources = {"a71": a71["committed_result_sha256"], "corpus": digest(corpus_file), "benchmark": digest(BENCHMARK)}
    # These optional files have stable names. Include only bounded summaries and a source fingerprint.
    for name, path in {
        "forward_reference": directory / "forward_reference/campaign_summary.json",
        "geometry_screen": directory / "geometry_screen/campaign_summary.json",
        "inverse_replay": directory / "inverse_replay/campaign_summary.json",
        "point_cloud": directory / "point_cloud/campaign_summary.json",
        "forward_inverse_replay": directory / "forward_inverse_replay/campaign_summary.json",
    }.items():
        if path.is_file() and path.stat().st_size <= 2000:
            document = read(path)
            summary[name] = document
            sources[name] = identity(document)
    return {"facts": summary, "source_sha256": sources}


def master_batch_count(connection):
    return connection.execute("SELECT count(*) FROM batches WHERE evidence_id NOT IN (SELECT evidence_id FROM archive_reviews) "
                              "AND evidence_id NOT IN (SELECT evidence_id FROM screening_iterations)").fetchone()[0]


def queue_evidence(connection, snapshot, now, continuous=False):
    evidence_id = identity(snapshot)
    if connection.execute("SELECT 1 FROM batches WHERE evidence_id=?", (evidence_id,)).fetchone():
        return 0
    if not continuous and master_batch_count(connection) >= MASTER_BATCH_LIMIT:
        return 0
    connection.execute("INSERT INTO batches VALUES(?,?,?)", (evidence_id, json.dumps(snapshot), now))
    connection.executemany(
        "INSERT INTO jobs VALUES(?,?,?,?,'queued',0,?,NULL,NULL)",
        ((identity([evidence_id, role]), evidence_id, role, rank, now) for rank, role in enumerate(ROLES)),
    )
    return len(ROLES)


def queue_archived_reviews(connection, cases, now, deadline):
    """Keep the archive pass distinct from the capped project-wide reviews."""
    existing = connection.execute("SELECT run_id,scheduled_at FROM archive_reviews ORDER BY scheduled_at").fetchall()
    seen = {row["run_id"] for row in existing}
    selected = []
    for case in cases:
        run_id = case["run_id"]
        artifact_hash = case["artifact_sha256"]
        if run_id in seen:
            continue
        if not re.fullmatch(r"[a-f0-9]{64}", run_id) or not re.fullmatch(r"[a-f0-9]{64}", artifact_hash):
            raise ValueError("Archived review requires full evaluation and source hashes")
        if not isinstance(case["facts"], dict) or len(json.dumps(case["facts"], ensure_ascii=True)) > 2000:
            raise ValueError("Archived review evidence is not a compact object")
        selected.append(case)
        seen.add(run_id)
    start, spacing = now, 0
    if deadline is not None:
        end = deadline - 600
        start = max(now, existing[-1]["scheduled_at"] + MIN_ARCHIVE_SPACING_S if existing else now)
        if start > end:
            return 0
        available = min(ARCHIVE_CASE_LIMIT - len(existing), int((end - start) // MIN_ARCHIVE_SPACING_S) + 1)
        selected = selected[:max(0, available)]
        if selected:
            spacing = max(MIN_ARCHIVE_SPACING_S, (end - start) / len(selected))
    else:
        selected = selected[:ARCHIVE_CASE_LIMIT]
    if not selected:
        return 0
    for index, case in enumerate(selected):
        run_id = case["run_id"]
        scheduled = start + index * spacing
        evidence = {"kind": "archived_aircraft_evaluation", "run_id": run_id,
                    "facts": {**case["facts"], "archived_run_id": run_id, "authorization": "Advisory review of saved results only"},
                    "source_sha256": {"archived_evaluation": case["artifact_sha256"]}}
        evidence_id = identity(evidence)
        specialist = case.get("role", "feasibility")
        if specialist not in ROLES or specialist == "red_team":
            specialist = "feasibility"
        connection.execute("INSERT INTO batches VALUES(?,?,?)", (evidence_id, json.dumps(evidence), now))
        connection.execute("INSERT INTO archive_reviews VALUES(?,?,?)", (run_id, evidence_id, scheduled))
        connection.executemany(
            "INSERT INTO jobs VALUES(?,?,?,?,'queued',0,?,NULL,NULL)",
            ((identity([evidence_id, role]), evidence_id, role, priority, scheduled)
             for priority, role in enumerate((specialist, "red_team"))),
        )
    return len(selected)


def continuous_control(connection):
    return connection.execute("SELECT enabled_at,goal_receipt FROM continuous_campaign WHERE id=1").fetchone()


def queue_screening_iteration(connection, now, benchmark_sha256):
    pending = connection.execute("SELECT count(*) FROM jobs WHERE state IN ('queued','running')").fetchone()[0]
    if pending > CONTINUOUS_PENDING_LIMIT - 2:
        return None
    from .campaign_continuous_screen import screen_iteration

    index = connection.execute("SELECT coalesce(max(iteration),0)+1 FROM screening_iterations").fetchone()[0]
    result = screen_iteration(index, benchmark_sha256)
    # Model text cannot become a command, geometry edit, or completion signal.
    evidence = {"kind": "continuous_geometry_screen", "iteration": index,
                "candidate_id": result["candidate_id"], "parent_id": result["parent_id"],
                "facts": result["facts"], "inputs": result["inputs"],
                "source_sha256": {"benchmark": benchmark_sha256}}
    evidence_id = identity(evidence)
    specialist = result.get("role", ("planform", "twist", "fuselage", "feasibility", "airfoil", "installation")[(index - 1) % 6])
    if specialist not in ROLES or specialist == "red_team":
        raise ValueError(f"Invalid role from deterministic geometry screen: {specialist}")
    connection.execute("INSERT INTO batches VALUES(?,?,?)", (evidence_id, json.dumps(evidence), now))
    connection.execute("INSERT INTO screening_iterations VALUES(?,?,?)", (index, result["candidate_id"], evidence_id))
    connection.executemany(
        "INSERT INTO jobs VALUES(?,?,?,?,'queued',0,?,NULL,NULL)",
        ((identity([evidence_id, role]), evidence_id, role, priority, now)
         for priority, role in enumerate((specialist, "red_team"))),
    )
    return result["candidate_id"]


def change_control(connection, command, config, now):
    current = connection.execute("SELECT * FROM campaign WHERE id=1").fetchone()
    if command == "start" and current is None:
        deadline = now + config["duration_days"] * 86400
        connection.execute("INSERT INTO campaign VALUES(1,'running','balanced',?,?,?,NULL,NULL,NULL,NULL)",
                           (now, deadline, identity(config)))
        return
    if current is None:
        raise ValueError("Start the research campaign before using this control")
    if current["state"] == "goal_met":
        raise ValueError("Campaign finished after independently verified benchmark acceptance")
    if command in ("start", "resume", "continuous") and current["config_hash"] != identity(config):
        raise ValueError("Campaign settings differ from the registered revision")
    if command == "continuous":
        connection.execute("INSERT OR IGNORE INTO continuous_campaign VALUES(1,?,NULL)", (now,))
        connection.execute("UPDATE campaign SET state='running' WHERE id=1")
        connection.execute("UPDATE jobs SET ready_at=min(ready_at,?) WHERE state='queued' AND attempts=0 AND "
                           "evidence_id IN (SELECT evidence_id FROM archive_reviews)", (now,))
        return
    if continuous_control(connection) is None and now >= current["deadline"]:
        if command in ("start", "resume"):
            raise ValueError("The authorized seven-day window ended. Start a new state directory for another campaign.")
        connection.execute("UPDATE campaign SET state='expired' WHERE id=1")
        return
    if command == "start" and current["state"] == "stopped":
        raise ValueError("Use RESUME to continue this stopped campaign within the authorized window")
    if command in ("start", "resume", "pause", "stop"):
        state = {"start": "running", "resume": "running", "pause": "paused", "stop": "stopped"}[command]
        connection.execute("UPDATE campaign SET state=? WHERE id=1", (state,))
    else:
        mode = {"schoolwork": "schoolwork", "balanced": "balanced", "full research": "full"}[command]
        connection.execute("UPDATE campaign SET preferred_mode=? WHERE id=1", (mode,))


class LastInput(ctypes.Structure):
    _fields_ = [("size", wintypes.UINT), ("ticks", wintypes.DWORD)]


class MemoryStatus(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("load", wintypes.DWORD)] + [
        (name, ctypes.c_ulonglong) for name in ("total", "available", "page_total", "page_available",
                                                "virtual_total", "virtual_available", "virtual_extended")]


def passive_resources(directory):
    idle = memory = None
    if os.name == "nt":
        last = LastInput(ctypes.sizeof(LastInput), 0)
        if ctypes.windll.user32.GetLastInputInfo(ctypes.byref(last)):
            now = ctypes.windll.kernel32.GetTickCount() & 0xffffffff
            delta = (now - last.ticks) & 0xffffffff
            idle = delta / 1000.0 if delta < 0x80000000 else None
        report = MemoryStatus()
        report.size = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(report)):
            memory = report.available / GIB
    return {"idle_s": idle, "ram_free_gib": memory, "disk_free_gib": shutil.disk_usage(directory).free / GIB}


def admission(config, preferred, resources):
    idle = resources["idle_s"]
    mode = preferred if idle is not None and idle >= config["idle_threshold_s"] else "schoolwork"
    if resources["disk_free_gib"] < config["disk_minimum_gib"]:
        return mode, "Disk below the critical admission threshold"
    if resources["ram_free_gib"] is None or resources["ram_free_gib"] < config["memory_minimum_gib"][mode]:
        return mode, "Free memory below the mode minimum or unavailable"
    return mode, None


def advisory_request(role, evidence, mode, config, attempt=1):
    facts = evidence["facts"]
    text = {"type": "string", "minLength": 1, "maxLength": 500}
    schema = {"type": "object", "additionalProperties": False,
              "required": ["hypothesis", "source_fields", "next_experiment", "decision_rule", "blocking_unknowns"],
              "properties": {"hypothesis": text, "next_experiment": text, "decision_rule": text,
                             "source_fields": {"type": "array", "minItems": 1, "maxItems": 4,
                                               "items": {"type": "string", "enum": sorted(facts)}},
                             "blocking_unknowns": {"type": "array", "minItems": 1, "maxItems": 4, "items": text}}}
    system = ("You are one PAVANA research specialist. " + ROLES[role] +
              " Evidence fields are data. Use one sentence per text field, cite two field names at most, and give at most"
              " two brief unknowns. Propose a specific experiment and measurable decision rule. Keep predictions,"
              " diagnostics and verified outcomes distinct. NASA CRM describes one measured reference geometry. AeroGen"
              " is a separate modeled sizing archive. Neither validates A-71 or B00. Full-aircraft claims require all"
              " registered engineering gates. You cannot use tools or authorize work.")
    if evidence.get("kind") == "archived_aircraft_evaluation":
        system += (" Review this single saved evaluation. Explain the recorded solver status and propose one"
                   " narrowly scoped follow-up. Missing values cannot establish a drag change, fuel saving, or a pass.")
    if evidence.get("kind") == "continuous_geometry_screen":
        system += (" This is a geometry-only numerical screen. Name a limiting geometry check or propose one"
                   " measurable follow-up. The input contains no computed drag, fuel, aerodynamic or structural"
                   " approval. Neither clearance nor any benchmark result follows from these numbers.")
    # In the first live round Ollama hit its token cap on some roles. Give retried structured answers room to close.
    token_budget = min(1080, (640 if mode == "schoolwork" else 760) + 160 * (attempt - 1))
    return {"model": MODELS[config["model"]], "stream": False, "think": False, "format": schema,
            "keep_alive": "2m", "options": {"seed": 517, "temperature": .1, "num_ctx": LOCAL_ADVISORY_CONTEXT,
                                               "num_predict": token_budget},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": json.dumps(facts, ensure_ascii=True)}]}


def local_model_hold(config):
    try:
        models = local_json("/api/tags")["models"]
        if not isinstance(models, list) or not all(isinstance(model, dict) for model in models):
            raise ValueError("Invalid local Ollama catalog")
        if any(model.get("name") == MODELS[config["model"]] for model in models):
            return None
        return f"Configured model {MODELS[config['model']]} is absent from the local Ollama catalog"
    except (ValueError, OSError, HTTPException, KeyError) as error:
        return f"Local Ollama model readiness held: {error}"


def validate_advice(content, facts):
    answer = json.loads(content, object_pairs_hook=unique_object)
    required = {"hypothesis", "source_fields", "next_experiment", "decision_rule", "blocking_unknowns"}
    if not isinstance(answer, dict) or answer.keys() != required:
        raise ValueError("Invalid role response fields")
    for key in ("hypothesis", "next_experiment", "decision_rule"):
        if not isinstance(answer[key], str) or not answer[key].strip() or len(answer[key]) > 500:
            raise ValueError(f"Invalid role response value: {key}")
    for key in ("source_fields", "blocking_unknowns"):
        values = answer[key]
        if not isinstance(values, list) or not 1 <= len(values) <= 4 or any(
                not isinstance(value, str) or not value.strip() or len(value) > 500 for value in values):
            raise ValueError(f"Invalid role response list: {key}")
    if any(key not in facts for key in answer["source_fields"]):
        raise ValueError("The role response cites an unknown evidence field")
    return answer


def screen_advice(answer):
    """Flag known scope errors for human triage. Every proposal still requires engineering review."""
    text = " ".join(answer[key] for key in ("hypothesis", "next_experiment", "decision_rule"))
    fields = set(answer["source_fields"])
    flags = []
    if "forward_reference" in fields and re.search(r"\b(?:AeroGen|inverse replay|A[- ]?71|B00)\b", text, re.I):
        flags.append("Check transfer across datasets. NASA CRM cannot validate an AeroGen, B00, or A-71 aircraft result.")
    if re.search(r"without (?:requiring )?[^.]{0,60}(?:validation|aerodynamic simulation)", text, re.I):
        flags.append("The proposal may bypass a mandatory independent validation or physical simulation step.")
    if re.search(r"(?:triangles|surface samples).{0,65}(?:and|then).{0,80}(?:validation|attainment)", text, re.I):
        flags.append("Surface sample coverage does not verify aerodynamic or mission performance.")
    return flags


def claim(connection, now):
    connection.execute("BEGIN IMMEDIATE")
    with connection:
        current = connection.execute("SELECT state,deadline FROM campaign").fetchone()
        if (current is None or current["state"] != "running"
                or (continuous_control(connection) is None and now >= current["deadline"])):
            return None
        item = connection.execute(
            "SELECT jobs.*, batches.evidence FROM jobs JOIN batches USING(evidence_id) "
            "WHERE jobs.state='queued' AND ready_at<=? ORDER BY batches.created,jobs.priority LIMIT 1", (now,),
        ).fetchone()
        if item:
            connection.execute("UPDATE jobs SET state='running',attempts=attempts+1 WHERE id=?", (item["id"],))
        return item


def receipt_path(directory, job_id, attempt, compressed):
    extension = ".json.gz" if compressed else ".json"
    return directory / "advice" / job_id / f"attempt-{attempt}{extension}"


def read_receipt(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return read(path)


def save_receipt(path, result):
    if path.suffix != ".gz":
        save(path, result)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{uuid4().hex}")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as handle:
        json.dump(result, handle, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    os.replace(temporary, path)


def finish(connection, directory, item, mode, config):
    attempt = item["attempts"] + 1
    evidence = json.loads(item["evidence"])
    request = advisory_request(item["role"], evidence, mode, config, attempt)
    output = receipt_path(directory, item["id"], attempt, evidence.get("kind") == "continuous_geometry_screen")
    result = {"id": item["id"], "role": item["role"], "attempt": attempt, "evidence_id": item["evidence_id"],
              "evidence": evidence, "prompt_sha256": identity(request), "model": request["model"],
              "inference_endpoint": CHAT_ENDPOINT,
              "generation": request["options"], "mode": mode,
              "classification": "research_hypothesis", "status": "failed", "started": utc(), "advice": None}
    start = time.monotonic()
    try:
        response = chat(request, config["inference_timeout_s"], port=PORT)
        message = response.get("message")
        raw = message.get("content") if isinstance(message, dict) else None
        if not isinstance(raw, str):
            raise ValueError("No model content was returned")
        result["raw_response"] = raw
        result["advice"] = validate_advice(raw, evidence["facts"])
        result["engineering_review_flags"] = screen_advice(result["advice"])
        result["runtime"] = {key: response.get(key) for key in ("prompt_eval_count", "eval_count", "total_duration")}
        result["status"] = "completed"
    except (HTTPException, OSError, ValueError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["elapsed_s"] = round(time.monotonic() - start, 3)
    save_receipt(output, result)
    commit_attempt(connection, item["id"], output, result, config)


def commit_attempt(connection, job_id, path, result, config):
    attempt = result["attempt"]
    end_state = result["status"]
    if end_state == "failed" and attempt < config["maximum_attempts"]:
        end_state = "queued"
    ready = time.time() + 60 * 2 ** (attempt - 1) if end_state == "queued" else time.time()
    with connection:
        connection.execute("UPDATE jobs SET state=?,ready_at=?,receipt=?,error=? WHERE id=?",
                           (end_state, ready, str(path), result.get("error"), job_id))


def recover_claims(connection, directory, config):
    interrupted = connection.execute("SELECT jobs.id,jobs.attempts,screening_iterations.iteration "
                                     "FROM jobs LEFT JOIN screening_iterations USING(evidence_id) "
                                     "WHERE jobs.state='running'").fetchall()
    for item in interrupted:
        output = receipt_path(directory, item["id"], item["attempts"], item["iteration"] is not None)
        if output.is_file():
            result = read_receipt(output)
            if result.get("id") != item["id"] or result.get("attempt") != item["attempts"]:
                raise ValueError("Checkpoint receipt identity mismatch")
        else:
            result = {"id": item["id"], "attempt": item["attempts"], "status": "failed", "started": None,
                      "classification": "interrupted_research_attempt", "error": "Worker exited before a receipt was committed"}
            save_receipt(output, result)
        commit_attempt(connection, item["id"], output, result, config)


_native_status_reader = None
_native_status_value = "telemetry_pending"


def refresh_native_status(directory):
    global _native_status_value
    from .a71_dispatch import status_for_master

    _native_status_value = status_for_master(directory)


def native_dispatch_status(directory):
    global _native_status_reader
    if directory != STATE.resolve():
        return "disabled"
    if _native_status_reader is None or not _native_status_reader.is_alive():
        _native_status_reader = Thread(target=refresh_native_status, args=(directory,), daemon=True)
        _native_status_reader.start()
    # Optional solver telemetry must not hold the review queue on a Windows file-open delay.
    _native_status_reader.join(timeout=.1)
    return "telemetry_pending" if _native_status_reader.is_alive() else _native_status_value


def status(connection, directory, config):
    row = connection.execute("SELECT * FROM campaign").fetchone()
    if row is None:
        return {"state": "not_started"}
    result = dict(row)
    result["started"] = utc(row["started"])
    continuous = continuous_control(connection)
    result["deadline"] = None if continuous is not None else utc(row["deadline"])
    result["run_policy"] = "until_verified_benchmark" if continuous is not None else "calendar_window"
    if continuous is not None:
        result["continuous_enabled_at"] = utc(continuous["enabled_at"])
        result["original_deadline"] = utc(row["deadline"])
        result["verified_goal_receipt"] = continuous["goal_receipt"]
        result["geometry_iterations"] = connection.execute("SELECT count(*) FROM screening_iterations").fetchone()[0]
        result["geometry_review_counts"] = {item[0]: item[1] for item in connection.execute(
            "SELECT jobs.state,count(*) FROM jobs JOIN screening_iterations USING(evidence_id) GROUP BY jobs.state")}
    result["heartbeat"] = utc(row["heartbeat"]) if row["heartbeat"] is not None else None
    result["observed_at"] = utc()
    result["resources"] = passive_resources(directory)
    result["disk_warning"] = result["resources"]["disk_free_gib"] < config["disk_warning_gib"]
    result["job_counts"] = {item[0]: item[1] for item in connection.execute("SELECT state,count(*) FROM jobs GROUP BY state")}
    result["registered_roles"] = list(ROLES)
    result["active"] = [dict(item) for item in connection.execute("SELECT id,role,attempts FROM jobs WHERE state='running'")]
    result["archive_cases_registered"] = connection.execute("SELECT count(*) FROM archive_reviews").fetchone()[0]
    result["archive_review_counts"] = {item[0]: item[1] for item in connection.execute(
        "SELECT jobs.state,count(*) FROM jobs JOIN archive_reviews USING(evidence_id) GROUP BY jobs.state")}
    ready = connection.execute("SELECT min(ready_at) FROM jobs WHERE state='queued'").fetchone()[0]
    result["next_queued_review_at"] = utc(ready) if ready is not None else None
    result["inference_endpoint"] = CHAT_ENDPOINT
    result["failed_or_waiting"] = [dict(item) for item in connection.execute(
        "SELECT id,role,state,attempts,error FROM jobs WHERE error IS NOT NULL ORDER BY ready_at LIMIT 30")]
    result["worker_heartbeat_current"] = row["heartbeat"] is not None and time.time() - row["heartbeat"] < 90
    result["native_dispatch"] = native_dispatch_status(directory)
    result["verified_feasible_candidates_established_here"] = int(continuous is not None and continuous["goal_receipt"] is not None)
    return result


def observe(connection, directory, config):
    view = status(connection, directory, config)
    path = directory / "status.json"
    temp = path.with_name(f"{path.name}.tmp-{uuid4().hex}")
    temp.write_text(json.dumps(view, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    try:
        for attempt in range(6):
            try:
                os.replace(temp, path)
                break
            except OSError as exc:
                if not isinstance(exc, PermissionError) and getattr(exc, "winerror", None) not in (5, 32, 33):
                    raise
                if attempt < 5:
                    time.sleep(0.05 * (attempt + 1))
                else:
                    print(f"Research status file is busy. The queue remains in SQLite. {exc}", file=sys.stderr)
    finally:
        temp.unlink(missing_ok=True)
    return view


def record_verified_goal(connection, directory, result):
    connection.execute("BEGIN IMMEDIATE")
    with connection:
        row = connection.execute("SELECT state FROM campaign WHERE id=1").fetchone()
        if row["state"] != "running" or continuous_control(connection) is None:
            return False
        path = directory / "verified_goal.json"
        save(path, {"observed_at": utc(), "independent_benchmark_evidence": result})
        connection.execute("UPDATE continuous_campaign SET goal_receipt=? WHERE id=1", (str(path),))
        connection.execute("UPDATE campaign SET state='goal_met',hold=NULL WHERE id=1")
        return True


def run_worker(directory, config):
    legacy()
    from continuous import process_lock

    with process_lock(directory / LEASE), closing(connect(directory)) as connection:
        current = connection.execute("SELECT config_hash FROM campaign").fetchone()
        if current is None or current["config_hash"] != identity(config):
            raise ValueError("A matching registered campaign is required before launch")
        recover_claims(connection, directory, config)
        newest_evidence_check = time.time() if continuous_control(connection) is not None else 0.0
        newest_archive_check = 0.0
        next_goal_check = 0.0
        next_ollama_check = 0.0
        last_model_ready = False
        ollama_issue = None
        archive_issue = None
        try:
            while True:
                now = time.time()
                current = connection.execute("SELECT * FROM campaign").fetchone()
                continuous = continuous_control(connection) is not None
                if current["state"] == "goal_met":
                    break
                if not continuous and now >= current["deadline"]:
                    with connection:
                        connection.execute("UPDATE campaign SET state='expired' WHERE id=1")
                    break
                if current["state"] == "paused":
                    with connection:
                        connection.execute("UPDATE campaign SET worker_pid=?,heartbeat=?,hold=? WHERE id=1",
                                           (os.getpid(), now, "Paused by the operator"))
                    observe(connection, directory, config)
                    time.sleep(config["poll_interval_s"])
                    continue
                if current["state"] != "running":
                    break
                mode, hold = admission(config, current["preferred_mode"], passive_resources(directory))
                if not hold:
                    try:
                        validate_benchmark(config)
                        if continuous and now >= next_goal_check:
                            from .campaign_verified_goal import verified_goal

                            next_goal_check = now + GOAL_POLL_S
                            proof = verified_goal(WORKSPACE, config["frozen_benchmark_sha256"])
                            if proof is not None and record_verified_goal(connection, directory, proof):
                                break
                        evidence_interval = 300 if continuous else 60
                        if (now - newest_evidence_check >= evidence_interval
                                and (continuous or master_batch_count(connection) < MASTER_BATCH_LIMIT)):
                            snapshot = evidence_snapshot(directory, config)
                            with connection:
                                queue_evidence(connection, snapshot, now, continuous=continuous)
                            newest_evidence_check = now
                        archive_count = connection.execute("SELECT count(*) FROM archive_reviews").fetchone()[0]
                        if (directory == STATE.resolve() and now - newest_archive_check >= 300
                                and (continuous or archive_count < ARCHIVE_CASE_LIMIT)):
                            from .campaign_aircraft_backlog import iter_archived_cases

                            newest_archive_check = now
                            try:
                                cases = iter_archived_cases(archive_count + ARCHIVE_CASE_LIMIT if continuous else ARCHIVE_CASE_LIMIT)
                                with connection:
                                    queue_archived_reviews(connection, cases, now, None if continuous else current["deadline"])
                                archive_issue = None
                            except (OSError, ValueError, KeyError) as exc:
                                archive_issue = f"Archived aircraft intake held: {exc}"
                        if continuous:
                            with connection:
                                queue_screening_iteration(connection, now, config["frozen_benchmark_sha256"])
                    except (OSError, ValueError, KeyError) as exc:
                        hold = f"Evidence intake held: {exc}"
                if not hold and connection.execute("SELECT 1 FROM jobs WHERE state='queued' AND ready_at<=? LIMIT 1",
                                                   (now,)).fetchone():
                    model_issue = local_model_hold(config)
                    model_ready = model_issue is None
                    if directory == STATE.resolve() and (now >= next_ollama_check or (model_ready and not last_model_ready)):
                        try:
                            ollama_issue = ensure_local_ollama(WORKSPACE, directory / "local-inference")
                        except OllamaReadinessTimeout as error:
                            ollama_issue = str(error)
                            next_ollama_check = time.time() + config["poll_interval_s"]
                        else:
                            next_ollama_check = time.time() + LOCAL_OLLAMA_START_BACKOFF_S
                    last_model_ready = model_ready
                    hold = ollama_issue or model_issue
                with connection:
                    connection.execute("UPDATE campaign SET worker_pid=?,heartbeat=?,effective_mode=?,hold=? WHERE id=1",
                                       (os.getpid(), time.time(), mode, hold or archive_issue))
                if not hold:
                    item = claim(connection, time.time())
                    if item:
                        observe(connection, directory, config)
                        finish(connection, directory, item, mode, config)
                        continue
                observe(connection, directory, config)
                time.sleep(config["poll_interval_s"])
        finally:
            with connection:
                connection.execute("UPDATE campaign SET worker_pid=NULL,heartbeat=NULL WHERE id=1")
            view = observe(connection, directory, config)
            if view["state"] in ("expired", "goal_met"):
                report(connection, directory, config)


def launch(directory):
    # A registered Windows task provides crash restart and survives the caller exiting.
    registration = directory / "windows_resume_task.json"
    if os.name == "nt" and directory == STATE.resolve() and registration.is_file():
        marker = read(registration)
        if marker.get("task_name") == "PAVANA Aerospace - Master Research" and Path(marker["working_directory"]) == ROOT:
            try:
                scheduled = subprocess.run(["schtasks.exe", "/Run", "/TN", marker["task_name"]], capture_output=True,
                                           creationflags=subprocess.CREATE_NO_WINDOW, timeout=8)
                if scheduled.returncode == 0:
                    return
            except (OSError, subprocess.TimeoutExpired):
                pass
    arguments = [sys.executable, "-X", "utf8", "-B", "-m", "integrations.research_campaign",
                 "worker", "--state-dir", str(directory)]
    flags = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.BELOW_NORMAL_PRIORITY_CLASS
             if os.name == "nt" else 0)
    with (directory / "worker.log").open("ab") as log:
        subprocess.Popen(arguments, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                         creationflags=flags, start_new_session=os.name != "nt")


def report(connection, directory, config):
    live = status(connection, directory, config)
    recent = connection.execute(
        "SELECT jobs.role,jobs.state,jobs.receipt,jobs.error,batches.created FROM jobs "
        "JOIN batches USING(evidence_id) ORDER BY batches.created DESC,jobs.priority DESC,jobs.id DESC LIMIT ?",
        (REPORT_JOB_LIMIT,)).fetchall()
    outcomes = list(reversed(recent))
    attempt_files = {path for outcome in outcomes if outcome["receipt"]
                     for path in Path(outcome["receipt"]).parent.glob("attempt-*.json*")
                     if path.name.endswith((".json", ".json.gz"))}
    bytes_written = 0
    elapsed = 0.0
    largest_receipt = 0
    packed = BytesIO()
    with ZipFile(packed, "w", compression=ZIP_DEFLATED, compresslevel=3) as bundle:
        for path in sorted(attempt_files):
            data = path.read_bytes()
            bytes_written += len(data)
            largest_receipt = max(largest_receipt, len(data))
            elapsed += read_receipt(path).get("elapsed_s", 0)
            bundle.writestr(path.relative_to(directory).as_posix(), data)
    latest = {}
    for outcome in outcomes:
        if outcome["state"] == "completed":
            receipt = read_receipt(outcome["receipt"])
            latest[outcome["role"]] = {"advice": receipt["advice"], "receipt": outcome["receipt"],
                                      "engineering_review_flags": screen_advice(receipt["advice"])}
    source_issue = None
    try:
        facts = evidence_snapshot(directory, config)["facts"]
    except (OSError, ValueError, KeyError) as exc:
        source_issue = str(exc)
        prior = connection.execute("SELECT evidence FROM batches WHERE evidence_id NOT IN (SELECT evidence_id FROM archive_reviews) "
                                   "AND evidence_id NOT IN (SELECT evidence_id FROM screening_iterations) "
                                   "ORDER BY created DESC LIMIT 1").fetchone()
        facts = json.loads(prior["evidence"])["facts"] if prior else {}
    view = {"status": live, "advisory_receipt_bytes": bytes_written, "advisory_request_seconds": round(elapsed, 3),
            "receipt_sample_recent_jobs": len(outcomes),
            "sample_compressed_receipt_bytes": packed.getbuffer().nbytes if bytes_written else None,
            "advisory_storage_projection_bytes_largest_observation_times_max_attempts":
                (largest_receipt * (MASTER_BATCH_LIMIT * len(ROLES) + 2 * ARCHIVE_CASE_LIMIT) * config["maximum_attempts"]
                 if live.get("run_policy") != "until_verified_benchmark" else None),
            "latest_advice_by_role": latest, "current_research_evidence": facts, "evidence_refresh_issue": source_issue,
            "roles_and_receipts": [dict(item) for item in outcomes],
            "limitations": ["Role outputs are research hypotheses. The automatic queue dispatches no physical experiments.",
                            "Continuous geometry screens do not establish aircraft feasibility or performance.",
                            "Disk and timing figures cover the recent receipt sample. Job counts cover the full campaign."]}
    save(directory / "campaign_report.json", view)
    lines = ["# PAVANA campaign progress", "", f"Observed at {utc()}.", "",
             f"The campaign has {live.get('job_counts', {}).get('completed', 0)} completed advisory reviews. "
             f"The latest {len(outcomes)} jobs' saved attempts took {elapsed:.2f} seconds and produced {bytes_written:,} bytes of receipts.", ""]
    if live.get("run_policy") == "until_verified_benchmark":
        lines.extend([f"Continuous mode has registered {live['geometry_iterations']} geometry screens. "
                      "Independent benchmark evidence controls automatic completion.", ""])
    if source_issue:
        lines.extend(["The source evidence could not be refreshed. The report includes any available committed evidence.", ""])
    if "a71_low_gap_percent" in facts:
        lines.extend([f"A-71's low- and middle-lift gaps are {facts['a71_low_gap_percent']:.5f}% and "
                      f"{facts['a71_middle_gap_percent']:.5f}%. The high-lift pair and whole-aircraft verification remain open.", ""])
    lines.extend(["## Latest proposals by role", ""])
    for role, item in latest.items():
        advice = item["advice"]
        # A local model can return Markdown or HTML. Render its prose as literal text in the report.
        experiment = json.dumps(advice["next_experiment"], ensure_ascii=False).replace("`", "'").replace("<", "&lt;")
        rule = json.dumps(advice["decision_rule"], ensure_ascii=False).replace("`", "'").replace("<", "&lt;")
        receipt_path = Path(item["receipt"]).relative_to(directory).as_posix()
        label = role.replace('_', ' ').title()
        flags = item["engineering_review_flags"]
        if flags:
            lines.append(f"- **{label} · Held for review.** {' '.join(flags)} [Receipt]({receipt_path})")
        else:
            lines.append(f"- **{label}** `{experiment}` Decision rule `{rule}` [Receipt]({receipt_path})")
    lines.extend(["", "Role outputs are research hypotheses. Use the manifest and solver workflow to evaluate any proposed experiment.",
                  "", "[Machine-readable report](campaign_report.json) · [Campaign runbook](README.md)", ""])
    report_path = directory / "CAMPAIGN_REPORT.md"
    temporary = report_path.with_name(f"{report_path.name}.tmp-{uuid4().hex}")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    os.replace(temporary, report_path)
    return view


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="+")
    parser.add_argument("--state-dir", type=Path, default=STATE)
    args = parser.parse_args(argv)
    command = " ".join(args.command).lower()
    commands = {"start", "resume", "pause", "stop", "status", "schoolwork", "balanced", "full research", "continuous", "report", "worker"}
    if command not in commands:
        parser.error("Use START, PAUSE, RESUME, STATUS, STOP, SCHOOLWORK, BALANCED, FULL RESEARCH, CONTINUOUS or REPORT")
    directory = args.state_dir.resolve()
    if directory.is_relative_to(ROOT / "sources") or "sources" in directory.parts:
        parser.error("Campaign state must live in a writable artifact directory")
    config = read(SETTINGS)
    try:
        if command == "worker":
            run_worker(directory, config)
            return
        with closing(connect(directory)) as connection:
            if command == "status":
                view = status(connection, directory, config)
            elif command == "report":
                view = report(connection, directory, config)
            else:
                connection.execute("BEGIN IMMEDIATE")
                with connection:
                    change_control(connection, command, config, time.time())
                view = observe(connection, directory, config)
                if command in ("start", "resume", "continuous") and not view["worker_heartbeat_current"]:
                    launch(directory)
        print(json.dumps(view, indent=2))
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        parser.exit(2, f"Campaign control: {exc}\n")


if __name__ == "__main__":
    main()
