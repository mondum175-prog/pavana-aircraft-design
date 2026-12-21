"""Recheck full candidate-bound evidence with the approved simulation benchmark."""

from contextlib import closing
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys

from ps.core import digest, identity, read, utc


VERSION = "simulation-1.0.0"
POLICY_SHA256 = "7a289e2a62f1f328b9ddbaaabe91e27f00d5b6a9335149cf78842f0ecf4504ae"
BENCHMARK = Path("outputs/Pristine_Skies_Benchmark")
RUNS = Path("outputs/Pristine_Skies_Fleet/runs")
REQUIRED_DOMAINS = frozenset({"mission_model", "geometry", "cabin", "runway", "loading", "handling",
                              "structural", "durability", "aeroelastic", "mesh", "existing_design_review"})
MODEL_PACKAGE = "Pristine_Skies_Optimization"
# These are the mission and propulsion source files shared by the registered
# fleets. The official evaluator imports them after checking their plan hashes.
FLEET_MODEL_PINS = {
    "mission.py": "0fe870aa9e48e6caabf7c260183ca460fab1f01c6388312a9a4665aca3c34d96",
    "verification/__init__.py": "b212fe662a3150ae6414292e642adc84f41fc1a6a5fd029066f9233082b4c244",
    "verification/common.py": "5471e3abcc15bde4a97259bdceb81deaef31595478c6119ddbff8efb60d6cd81",
    "verification/propulsion.py": "4cdbaa2856bb3cf806fa7eae6f8a5db07fe869d1f3cbab338ef40e202f80d84c",
}
EVIDENCE_ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, RuntimeError,
                   sqlite3.Error, subprocess.SubprocessError)


def sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def safe_file(directory, relative):
    relative = Path(relative)
    path = (directory / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(directory) or not path.is_file():
        raise ValueError("An evidence file escaped its expected directory or is missing")
    return path


def checked_file(directory, relative, expected):
    path = safe_file(directory, relative)
    if not sha(expected) or digest(path) != expected:
        raise ValueError("An evidence file differs from its registered checksum")
    return path


def read_policy(workspace, expected):
    if expected != POLICY_SHA256:
        raise ValueError("Unrecognized benchmark SHA-256")
    policy_path = checked_file(workspace, BENCHMARK / "benchmark.v1.json", expected)
    policy = read(policy_path)
    if policy["version"] != VERSION or set(policy["mandatory"]) != set(policy["requirements"]) - {"sensitivity_airports"}:
        raise ValueError("Unrecognized mandatory benchmark coverage")
    for relative, checksum in policy["source_sha256"].items():
        checked_file(workspace, relative, checksum)
    return policy


def registered_plan(fleet, digest_policy):
    plan_path = safe_file(fleet, "plan.json")
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes.decode("utf-8-sig"))
    serialized = {key: value for key, value in plan.items() if key not in ("identity", "created_utc")}
    if identity(serialized) != plan["identity"] or plan["registry"]["version"] != "3.2.0":
        raise ValueError("Fleet plan identity or engineering registry changed")
    registration = plan["simulation_benchmark"]
    if registration["version"] != VERSION or registration["sha256"] != digest_policy:
        raise ValueError("Fleet plan is outside the approved benchmark registry")
    for name, checksum in FLEET_MODEL_PINS.items():
        key = f"{MODEL_PACKAGE}/{name}"
        if plan["snapshot_hashes"][key] != checksum:
            raise ValueError("Fleet mission model is outside the approved source revision")
        checked_file(fleet, f"source/{key}", checksum)
    return plan, plan_path, sha256(plan_bytes).hexdigest()


def packet_attachments(path, packet):
    artifacts, evidence = packet.get("artifacts"), packet.get("evidence")
    if not isinstance(artifacts, dict) or not isinstance(evidence, dict) or set(artifacts) != set(evidence):
        raise ValueError("Candidate evidence domains and their provenance disagree")
    if not REQUIRED_DOMAINS <= set(evidence):
        raise ValueError("A mandatory evidence domain is missing")
    attachments = {}
    for domain, references in artifacts.items():
        if not isinstance(evidence[domain], dict) or not evidence[domain] or not isinstance(references, list) or not references:
            raise ValueError("A candidate evidence domain lacks supporting artifacts")
        attachments[domain] = [{"path": checked_file(path.parent, reference["path"], reference["sha256"]),
                                "sha256": reference["sha256"]} for reference in references]
    return attachments


def completed_candidates(fleet, candidate):
    ledger = safe_file(fleet, "fleet.sqlite3")
    with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro", uri=True, timeout=2)) as connection:
        connection.row_factory = sqlite3.Row
        return connection.execute("""SELECT job_id, family, candidate_sha256, archive_path, archive_sha256,
                                            record_path, record_sha256 FROM jobs
                                      WHERE status='completed' AND candidate_sha256=?
                                        AND family IN ('MK-II-A','MK-II-B','MK-II-C') ORDER BY job_id""",
                                  (candidate,)).fetchall()


def replay_evaluator(script, fleet, job_id, packet):
    # The approved checker reads committed artifacts and an immutable ledger
    # row. It imports no solver or agent tools and executes no VSPAERO process.
    args = [sys.executable, "-E", "-S", "-B", "-X", "utf8", str(script), "--fleet", str(fleet),
            "--job", job_id, "--evidence", str(packet)]
    result = subprocess.run(args, cwd=script.parent, stdin=subprocess.DEVNULL, capture_output=True,
                            encoding="utf-8", timeout=60, check=True,
                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    return json.loads(result.stdout)


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def replayed_fuel_win(report, policy):
    mission = report["mission"]
    rule = policy["comparison_model"]["win_rule"]
    candidate_nominal, candidate_adverse = mission["candidate_nominal"], mission["candidate_adverse"]
    for point, expected_scale in ((candidate_nominal, 1), (candidate_adverse, rule["candidate_fuel_flow_scale"])):
        if (point["dispatch_screen_pass"] is not True or not positive(point["fuel_flow_scale"])
                or point["fuel_flow_scale"] != expected_scale or not positive(point["burned_block_fuel_kg"])):
            raise ValueError("The replayed candidate dispatch or fuel readback is invalid")
    references = mission["reference_aircraft"]
    compared = report["results"]["competitive_mission_comparison"]["comparisons"]
    if set(references) != set(policy["comparison_model"]["comparators"]) or set(references) != set(compared):
        raise ValueError("The comparison replay lacks a declared reference")
    wins = {}
    for aircraft, reference in references.items():
        adverse = reference["adverse"]
        if adverse["fuel_flow_scale"] != rule["comparator_fuel_flow_scale"] or not positive(adverse["burned_block_fuel_kg"]):
            raise ValueError("The reference fuel calculation differs from the frozen schedule")
        eligible = reference["nominal"]["dispatch_screen_pass"] is True and adverse["dispatch_screen_pass"] is True
        limit = (1 - rule["minimum_improvement_fraction"]) * adverse["burned_block_fuel_kg"]
        if eligible and candidate_adverse["burned_block_fuel_kg"] <= limit:
            if compared[aircraft]["passed"] is not True or compared[aircraft]["threshold_kg"] != limit:
                raise ValueError("Fuel margin does not reproduce the recorded comparator win")
            wins[aircraft] = limit
    if len(wins) < rule["minimum_comparator_wins"]:
        raise ValueError("No qualifying adverse-case comparison win was reproduced")
    return {"nominal_kg": candidate_nominal["burned_block_fuel_kg"], "adverse_kg": candidate_adverse["burned_block_fuel_kg"],
            "winning_reference_thresholds_kg": wins}


def check_candidate(workspace, fleet, plan_registration, row, packet, packet_sha, attachments, policy, policy_sha):
    plan, plan_path, plan_sha = plan_registration
    job_id, candidate = row["job_id"], row["candidate_sha256"]
    if not re.fullmatch(r"MK-II-[ABC]-[0-9]{7,}", job_id) or not job_id.startswith(row["family"] + "-"):
        raise ValueError("Unexpected completed Mk II job identity")
    record = checked_file(fleet, row["record_path"], row["record_sha256"])
    archive = checked_file(fleet, row["archive_path"], row["archive_sha256"])
    if not record.is_relative_to(fleet / "records") or not archive.is_relative_to(fleet / "archives"):
        raise ValueError("Job files are outside the committed fleet directories")
    if digest(packet) != packet_sha:
        raise ValueError("Candidate evidence changed before replay")
    script = workspace / BENCHMARK / "evaluate.py"
    report = replay_evaluator(script, fleet, job_id, packet)
    expected = {"campaign": fleet.name, "job_id": job_id, "benchmark_version": VERSION, "benchmark_sha256": policy_sha,
                "input_sha256": packet_sha, "candidate_sha256": candidate, "source_archive_sha256": row["archive_sha256"]}
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError("The replay was for different evidence or another candidate")
    results = report["results"]
    if (report["passed_simulation_benchmark"] is not True or set(results) != set(policy["requirements"])
            or not all(results[key]["status"] == "pass" for key in policy["mandatory"])):
        return None
    fuel = replayed_fuel_win(report, policy)
    if (digest(packet) != packet_sha or digest(plan_path) != plan_sha or digest(record) != row["record_sha256"]
            or digest(archive) != row["archive_sha256"]):
        raise ValueError("Candidate evidence changed during the verification replay")
    for group in attachments.values():
        for item in group:
            if digest(item["path"]) != item["sha256"]:
                raise ValueError("A candidate attachment changed during replay")
    read_policy(workspace, policy_sha)
    registered_plan(fleet, policy_sha)

    def relative(path):
        return path.relative_to(workspace).as_posix()

    return {
        **expected, "classification": "independently_replayed_simulation_benchmark_pass",
        "passed_simulation_benchmark": True, "verified_at_utc": utc(),
        "record_path": relative(record), "record_sha256": row["record_sha256"], "archive_path": relative(archive),
        "packet_path": relative(packet), "evaluator_path": relative(script), "evaluator_sha256": digest(script),
        "registered_plan_identity": plan["identity"], "registered_plan_sha256": plan_sha, "replay_report_sha256": identity(report),
        "passed_mandatory_gates": sorted(policy["mandatory"]), "fuel": fuel,
        "attachment_sha256": {domain: [item["sha256"] for item in refs] for domain, refs in attachments.items()},
    }


def verified_goal(workspace: Path, benchmark_sha256: str) -> dict | None:
    """Return a current independent replay receipt for a fully verified candidate."""
    workspace = Path(workspace).resolve()
    try:
        policy = read_policy(workspace, benchmark_sha256)
    except EVIDENCE_ERRORS:
        return None
    runs = (workspace / RUNS).resolve()
    if not runs.is_relative_to(workspace):
        return None
    for fleet in sorted(runs.glob("*")):
        if (not fleet.is_dir() or fleet.resolve() != fleet
                or not (fleet / "evidence").is_dir()):
            continue
        try:
            plan_registration = registered_plan(fleet, benchmark_sha256)
        except EVIDENCE_ERRORS:
            continue
        for possible in sorted((fleet / "evidence").glob("*/packet.json")):
            candidate = possible.parent.name
            if not sha(candidate):
                continue
            try:
                path = safe_file(fleet, f"evidence/{candidate}/packet.json")
                if path.parent != fleet / "evidence" / candidate:
                    continue
                packet_bytes = path.read_bytes()
                packet = json.loads(packet_bytes.decode("utf-8-sig"))
                if any(packet.get(key) != value for key, value in {"benchmark_version": VERSION,
                        "benchmark_sha256": benchmark_sha256, "candidate_sha256": candidate}.items()):
                    continue
                attachments = packet_attachments(path, packet)
                jobs = completed_candidates(fleet, candidate)
            except EVIDENCE_ERRORS:
                continue
            for job in jobs:
                if packet.get("archive_sha256") != job["archive_sha256"]:
                    continue
                try:
                    receipt = check_candidate(workspace, fleet, plan_registration, job, path, sha256(packet_bytes).hexdigest(),
                                              attachments, policy, benchmark_sha256)
                except EVIDENCE_ERRORS:
                    continue
                if receipt is not None:
                    return receipt
    return None
