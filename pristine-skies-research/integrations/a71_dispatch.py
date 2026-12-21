"""Local, single-slot dispatch for A-71's native full-CAD checks."""

import argparse
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

from .campaign_verified_goal import POLICY_SHA256, verified_goal


PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parents[1]
STATE = PROJECT / "artifacts/a71_native_dispatch"
PITCH_INTAKE = PROJECT / "artifacts/pitching_moment/aircraft-intake.json"
PITCH_CONFIG = PROJECT / "configs/pitching_moment.v2.json"
PITCH_INTAKE_SCHEMA = "pavana-a71-aircraft-intake-v2"
PITCH_POLICY = "pavana-pitching-moment-v2"
CAMPAIGN_ID = re.compile(r"pm-[0-9a-f]{25}")
SHA256 = re.compile(r"[0-9a-f]{64}")
NATIVE_WORK = WORKSPACE / "work/a71n"
STOP = NATIVE_WORK / "STOP"
FULL_AIRCRAFT_MODE = NATIVE_WORK / "full-aircraft-mode.json"
MASTER = PROJECT / "artifacts/master_campaign"
BENCHMARK = WORKSPACE / "outputs/Pristine_Skies_Benchmark"
FLEET = WORKSPACE / "outputs/Pristine_Skies_Fleet/runs/tank_a71_v1"
AIRFOIL = WORKSPACE / "work/airfoil_tandem"
BASELINE_JOB = "MK-II-A-0000072"
BASELINE_CANDIDATE = "83e7445f2671871169da384b81cbe1acae83aa1cdd8f620fe62bf106aa1271e8"
REVISION = "revision_v2_low"
RESERVE_BYTES = 25 * 2**30
RAM_LIMIT_BYTES = 48_000_000_000
RAM_PACKET_BYTES = 3_000_000_000
POLL_SECONDS = 12
RETRY_SECONDS = (0, 300, 1200)
WAKE_PROFILES = ("standard", "dense", "damped")


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, data, *, allow_busy=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.tmp-{uuid4().hex}")
    try:
        temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for attempt in range(8):
            try:
                os.replace(temp, path)
                return
            except OSError as exc:
                if getattr(exc, "winerror", None) not in (5, 32, 33) and not isinstance(exc, PermissionError):
                    raise
                if attempt < 7:
                    time.sleep(0.1 * (attempt + 1))
                elif not allow_busy:
                    raise
    finally:
        temp.unlink(missing_ok=True)


def read_state(path, default=None):
    # FILE_SHARE_DELETE lets the running solver publish an atomic replacement.
    if os.name == "nt":
        import msvcrt
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        open_file = kernel.CreateFileW
        open_file.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                              wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
        open_file.restype = wintypes.HANDLE
        handle = open_file(str(path), 0x80000000, 7, None, 3, 128, None)
        if handle == ctypes.c_void_p(-1).value:
            error = ctypes.get_last_error()
            if error in (2, 3):
                return default
            raise ctypes.WinError(error)
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        with os.fdopen(descriptor, encoding="utf-8-sig") as stream:
            return json.load(stream)
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return default


@contextmanager
def lease(path):
    import msvcrt

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def physical_used():
    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in
            ("total", "available", "page_total", "page_available", "virtual_total",
             "virtual_available", "extended_available")
        ]

    status = Memory()
    status.length = ctypes.sizeof(status)
    if not ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError(ctypes.get_last_error())
    return status.total - status.available


def live_pid(pid):
    if type(pid) is not int or pid < 1:
        return False
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        return bool(kernel.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code)) and code.value == 259)
    finally:
        kernel.CloseHandle(ctypes.c_void_p(handle))


def status_for_master(directory):
    if Path(directory).resolve() != MASTER.resolve():
        return "disabled"
    try:
        row = read_state(STATE / "status.json") or {}
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(row["updated_utc"])).total_seconds()
        if row.get("benchmark_sha256") == POLICY_SHA256 and age < 180:
            return row["phase"]
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return "disabled"


def case_matrix(wing_id=None):
    cases = [("destination_cruise", "13x33", .35), ("reserve_cruise", "13x33", None)]
    for mesh in ("13x33", "19x49", "25x65"):
        cases.extend(("destination_cruise", mesh, lift) for lift in (.35, .20, .55)
                     if (mesh, lift) != ("13x33", .35))
    cases.extend(("reserve_cruise", mesh, None) for mesh in ("19x49", "25x65"))
    cases.extend((f"{phase}_{height}", "19x49", None)
                 for phase in ("climb", "descent") for height in (5000, 15000, 25000))
    cases.append(("hold", "19x49", None))
    prefix = f"{wing_id}-" if wing_id else ""
    return [{"id": f"{prefix}{label}-{mesh}-{round(1000 * lift) if lift is not None else 'mission'}",
             "case": label, "mesh": mesh, "target_cl": lift, "revision": REVISION, "wing_candidate": wing_id}
            for label, mesh, lift in cases]


def active_wing_handoff(state):
    """Read the legacy nomination only when the v2 campaign is absent."""
    settings = read_state(state / "wing-handoff-enabled.json") or {}
    if settings.get("benchmark_sha256") != POLICY_SHA256:
        return None
    row = read_state(AIRFOIL / "shape_search/status.json") or {}
    result = row.get("best_pitch_eligible") or {}
    identifier = result.get("id")
    improvement = result.get("improvement_vs_section11_percent")
    extra_pitch = result.get("max_extra_abs_cmy")
    if (isinstance(identifier, str) and re.fullmatch(r"shape-[0-9a-f]{18}", identifier)
            and result.get("status") == "matched" and result.get("improves_at_all_lift_points") is True
            and result.get("pitch_preference_met") is True and type(improvement) in (float, int)
            and math.isfinite(improvement) and improvement > 0 and type(extra_pitch) in (float, int)
            and math.isfinite(extra_pitch) and extra_pitch <= .005):
        return identifier
    return None


def valid_campaign_intake(document):
    return (isinstance(document, dict)
            and document.get("schema") == PITCH_INTAKE_SCHEMA
            and document.get("benchmark_sha256") == POLICY_SHA256
            and document.get("policy") == PITCH_POLICY
            and isinstance(document.get("candidate_id"), str)
            and CAMPAIGN_ID.fullmatch(document["candidate_id"]) is not None
            and isinstance(document.get("receipt_path"), str)
            and Path(document["receipt_path"]).is_absolute()
            and ("drag_reference_sha256" not in document or
                 isinstance(document["drag_reference_sha256"], str) and SHA256.fullmatch(document["drag_reference_sha256"]))
            and all(isinstance(document.get(key), str) and SHA256.fullmatch(document[key])
                    for key in ("receipt_sha256", "section_sha256")))


def next_native_case(state, journal, baseline):
    try:
        intake = read_state(PITCH_INTAKE)
    except (OSError, ValueError):
        intake = {}
    if intake is None and not PITCH_CONFIG.is_file():
        proposed = active_wing_handoff(state)
        if proposed:
            return pending(case_matrix(proposed), journal) or pending(baseline, journal)
        return pending(baseline, journal)
    if not valid_campaign_intake(intake):
        return pending(baseline, journal)

    variants = [{**case, "aircraft_intake": intake} for case in case_matrix(intake["candidate_id"])]
    initial = journal["cases"].get(variants[0]["id"], {})
    baseline_case = pending(baseline, journal)
    if not initial:
        started = [row for row in journal["cases"].values() if row.get("started_utc")]
        last = max(started, key=lambda row: row["started_utc"]) if started else {}
        if baseline_case and last.get("case", {}).get("aircraft_intake"):
            return baseline_case
        return variants[0]
    if baseline_case:
        return baseline_case
    if initial.get("status") == "native_trim_accepted":
        return pending(variants, journal)
    return pending(variants[:1], journal)


def master_goal(master, journal):
    receipt = master.get("verified_goal_receipt")
    if master.get("state") != "goal_met" or not isinstance(receipt, str):
        return None
    path = Path(receipt).resolve()
    if path != (MASTER / "verified_goal.json").resolve():
        return None
    record = (read_state(path) or {}).get("independent_benchmark_evidence") or {}
    return bound_goal(record, journal)


def bound_goal(record, journal):
    observed = {entry.get("native_candidate_sha256") for entry in journal["cases"].values() if entry.get("native_candidate_sha256")}
    if (record.get("passed_simulation_benchmark") is True
            and record.get("benchmark_sha256") == POLICY_SHA256
            and record.get("candidate_sha256") in observed | {BASELINE_CANDIDATE}):
        return record
    return None


def standalone_enabled():
    marker = read_state(FULL_AIRCRAFT_MODE)
    if marker is None:
        return False
    if (not isinstance(marker, dict) or marker.get("mode") != "full_aircraft"
            or marker.get("benchmark_sha256") != POLICY_SHA256
            or sha256((BENCHMARK / "benchmark.v1.json").read_bytes()).hexdigest() != POLICY_SHA256):
        raise ValueError("Standalone full-aircraft mode requires the explicit frozen benchmark marker")
    return True


def admission(master, *, standalone=False):
    if not standalone:
        if master.get("state") not in ("running", "goal_met"):
            return f"Master Research state is {master.get('state', 'unavailable')}"
        airfoil = [read_state(AIRFOIL / lane / "status.json") or {} for lane in ("continuous", "shape_search")]
        if any(row.get("phase") != "searching" or len(row.get("active", ())) != count
               or (datetime.now(timezone.utc) - datetime.fromisoformat(row["updated_utc"])).total_seconds() > 120
               for row, count in zip(airfoil, (32, 8))):
            return "Waiting for the 32 standard and 8 expanded airfoil slots"
    if shutil.disk_usage(WORKSPACE).free < RESERVE_BYTES:
        return "Waiting for verified Seagate offload to restore storage headroom"
    if physical_used() + RAM_PACKET_BYTES > RAM_LIMIT_BYTES:
        return "Waiting for reserved memory for one native aircraft solve"
    return None


def baseline_evaluation(state):
    record = read_state(FLEET / "records/MK-II-A-0000072.json") or {}
    # Existing fleets can prefix a record filename with an attachment timestamp.
    candidate = record.get("candidate_sha256")
    if not candidate:
        import sqlite3
        from contextlib import closing
        db = (FLEET / "fleet.sqlite3").resolve()
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=5)) as conn:
            row = conn.execute("SELECT candidate_sha256 FROM jobs WHERE job_id=? AND status='completed'",
                               (BASELINE_JOB,)).fetchone()
        if not row:
            raise ValueError("The registered A-71 archive is unavailable")
        candidate = row[0]
    if candidate != BASELINE_CANDIDATE:
        raise ValueError("The registered A-71 baseline candidate has changed")
    packet = FLEET / "evidence" / candidate / "packet.json"
    signature = sha256(packet.read_bytes()).hexdigest() if packet.is_file() else None
    prior = read_state(state / "baseline-evaluation-receipt.json") or {}
    report_path = state / "a71-baseline-evaluation.json"
    if "packet_sha256" in prior and prior["packet_sha256"] == signature and report_path.is_file():
        return prior
    args = [sys.executable, "-E", "-S", "-B", "-X", "utf8", str(BENCHMARK / "evaluate.py"),
            "--fleet", str(FLEET), "--job", BASELINE_JOB]
    if signature is not None:
        args.extend(["--evidence", str(packet)])
    result = subprocess.run(args, cwd=BENCHMARK, stdin=subprocess.DEVNULL, capture_output=True,
                            encoding="utf-8", check=True, timeout=120, creationflags=subprocess.CREATE_NO_WINDOW)
    report = json.loads(result.stdout)
    if report.get("benchmark_sha256") != POLICY_SHA256 or report.get("candidate_sha256") != candidate:
        raise ValueError("The evaluator returned a mismatched candidate or benchmark")
    save(report_path, report)
    receipt = {"packet_sha256": signature, "candidate_sha256": candidate, "evaluated_utc": now(),
               "report": str(report_path), "gates": {key: row["status"] for key, row in report["results"].items()}}
    save(state / "baseline-evaluation-receipt.json", receipt)
    return receipt


def write_status(state, phase, baseline=None, journal=None, **details):
    data = {"phase": phase, "benchmark_sha256": POLICY_SHA256, "updated_utc": now(), "pid": os.getpid(),
            "solver_slot_limit": 1, "diagnostic_cad_revision": REVISION,
            "full_aircraft_pass_claimed": phase == "verified_aircraft_pass", **details}
    if baseline:
        statuses = tuple(baseline["gates"].values())
        data["baseline_evidence"] = {"report": baseline["report"], "gates_passed": statuses.count("pass"),
                                     "gates_missing": statuses.count("missing"), "gates_failed": statuses.count("fail")}
    if journal:
        data["attempted_cases"] = len(journal["cases"])
        data["accepted_native_cases"] = sum(row.get("status") == "native_trim_accepted"
                                            for row in journal["cases"].values())
    save(state / "status.json", data, allow_busy=True)
    return data


def launch(state, case, journal, baseline, *, admission_mode='master_coupled'):
    run = journal["cases"].get(case["id"]) or {}
    number = run.get("attempts", 0) + 1
    short_id = sha256(case["id"].encode("ascii")).hexdigest()[:12]
    folder = NATIVE_WORK / short_id / f"attempt-{number:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    entry = {"status": "starting", "attempts": number, "started_utc": now(), "path": str(folder), "case": case}
    journal["cases"][case["id"]] = entry
    save(state / "dispatch-journal.json", journal)
    args = [sys.executable, "-u", "-B", "-X", "utf8", "-m", "integrations.a71_native_verification",
            "--state-dir", str(folder), "--case", case["case"], "--mesh", case["mesh"],
            "--revision", case["revision"], "--stop-file", str(STOP),
            "--wake-profile", case.get("wake_profile", "standard")]
    if case.get("wing_candidate"):
        args.extend(["--wing-candidate", case["wing_candidate"], "--handoff-dir",
                     str(NATIVE_WORK / "handoff" / case["wing_candidate"])])
    if case.get("aircraft_intake"):
        intake_path = folder / "aircraft-intake.json"
        save(intake_path, case["aircraft_intake"])
        args.extend(["--aircraft-intake", str(intake_path)])
    if case["target_cl"] is not None:
        args.extend(["--target-cl", str(case["target_cl"])])
    with (folder / "worker.log").open("ab") as log:
        proc = subprocess.Popen(args, cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        entry.update(status="running", child_pid=proc.pid)
        save(state / "dispatch-journal.json", journal)
        while proc.poll() is None:
            lane = folder / "aero" / case["case"]
            nested = sorted(lane.glob("*/status.json"))
            try:
                progress = read_state(nested[0] if nested else folder / "status.json") or {}
            except (OSError, ValueError):
                progress = {}
            write_status(state, "native_solver_active", baseline, journal, case=case, child_pid=proc.pid,
                         native_stage=progress.get("phase", progress.get("status", progress.get("state"))),
                         evidence_directory=str(folder), admission_mode=admission_mode)
            time.sleep(5)
    return commit_result(state, case["id"], journal, proc.returncode)


def commit_result(state, case_id, journal, exit_code):
    item = journal["cases"][case_id]
    path = Path(item["path"]) / "result.json"
    result = read_state(path) or {}
    approved = result.get("inputs") or {}
    accepted = (result.get("state") == "trim_checked" and bool(result.get("independent_trim_receipt"))
                and approved.get("benchmark_sha256") == POLICY_SHA256)
    intake = item.get("case", {}).get("aircraft_intake")
    if intake:
        accepted = (accepted and approved.get("wing_candidate") == intake["candidate_id"]
                    and approved.get("source_section_sha256") == intake["section_sha256"]
                    and approved.get("aircraft_intake_receipt_sha256") == intake["receipt_sha256"])
    if accepted:
        status = "native_trim_accepted"
    elif exit_code != 0 or not result or result.get("state") == "paused":
        status = "native_retryable"
    else:
        status = "native_trim_unverified"
    item.update(status=status, result=str(path) if result else None, exit_code=exit_code,
                finished_utc=now(), finished_epoch=time.time())
    candidate = (result.get("native_candidate") or {}).get("candidate_sha256")
    if accepted and isinstance(candidate, str) and re.fullmatch(r"[a-f0-9]{64}", candidate):
        item["native_candidate_sha256"] = candidate
    item.pop("child_pid", None)
    save(state / "dispatch-journal.json", journal)
    update_mesh_diagnostics(state, journal)
    return item


def update_mesh_diagnostics(state, journal):
    groups = {}
    for item in journal["cases"].values():
        if item.get("status") != "native_trim_accepted" or not item.get("result"):
            continue
        result = read_state(Path(item["result"])) or {}
        inputs = result.get("inputs") or {}
        mesh = inputs.get("mesh")
        if inputs.get("case") != "destination_cruise" or mesh not in ([19, 49], [25, 65]):
            continue
        native = result.get("independent_trim_receipt") or {}
        point = native.get("point") or {}
        cdiw = point.get("cdiw")
        c_l = inputs.get("target_cl")
        if c_l not in (.20, .35, .55) or type(cdiw) not in (int, float) or cdiw <= 0 or not math.isfinite(cdiw):
            continue
        model = inputs.get("cad_sha256") or inputs.get("model_sha256") or inputs.get("full_cad_sha256")
        if not isinstance(model, str) or not re.fullmatch(r"[a-f0-9]{64}", model):
            continue
        comparable = (model, c_l, json.dumps(inputs.get("flight_condition"), sort_keys=True),
                      json.dumps(inputs.get("wake"), sort_keys=True))
        groups.setdefault(comparable, {})[tuple(mesh)] = (cdiw, item["result"])
    gaps = []
    for (model, lift, _, _), mesh in groups.items():
        if (19, 49) not in mesh or (25, 65) not in mesh:
            continue
        coarse, medium_path = mesh[(19, 49)]
        fine, fine_path = mesh[(25, 65)]
        gap = abs(coarse - fine) / fine
        gaps.append({"whole_cad_model_sha256": model, "target_cl": lift, "relative_cdiw_gap": gap,
                     "within_1_percent": gap <= .01, "medium_receipt": medium_path, "fine_receipt": fine_path})
    save(state / "native-mesh-diagnostics.json", {"updated_utc": now(), "matched_model_and_wake_drag_pairs": gaps,
                                                 "full_aircraft_verification_claimed": False})


def pending(cases, journal):
    for case in cases:
        row = journal["cases"].get(case["id"], {})
        count = row.get("attempts", 0)
        if not count:
            return case
        outcome = row.get("status")
        if (outcome in {"native_retryable", "native_trim_unverified"} and count < len(RETRY_SECONDS)
                and time.time() >= row["finished_epoch"] + RETRY_SECONDS[count]):
            profile = WAKE_PROFILES[count] if outcome == "native_trim_unverified" else row.get("case", {}).get("wake_profile", "standard")
            return {**case, "wake_profile": profile}
    return None


def dispatch(state, once):
    with lease(state / "worker.lock") as owned:
        if not owned:
            return 0
        cases = case_matrix()
        journal = read_state(state / "dispatch-journal.json", {"cases": {}})
        baseline = None
        baseline_at = float("-inf")
        independent_goal_at = float("-inf")
        loaded_source = sha256(Path(__file__).read_bytes()).digest()
        admission_mode = "master_coupled"
        while True:
            try:
                if STOP.is_file():
                    write_status(state, "paused", baseline, journal, admission_mode=admission_mode)
                    return 0
                standalone = standalone_enabled()
                admission_mode = "standalone_full_aircraft" if standalone else "master_coupled"
                master = {} if standalone else read_state(MASTER / "status.json") or {}
                goal = master_goal(master, journal)
                if standalone and time.monotonic() - independent_goal_at > 100:
                    independent_goal_at = time.monotonic()
                    goal = bound_goal(verified_goal(WORKSPACE, POLICY_SHA256) or {}, journal)
                if goal:
                    write_status(state, "verified_aircraft_pass", baseline, journal, goal=goal,
                                 admission_mode=admission_mode)
                    return 0
                blocked = next(((name, row) for name, row in journal["cases"].items()
                                if row.get("status") in {"starting", "running"}), None)
                if blocked:
                    name, old = blocked
                    if live_pid(old.get("child_pid")):
                        write_status(state, "adopt_waiting_native_process", baseline, journal,
                                     case_id=name, child_pid=old["child_pid"], admission_mode=admission_mode)
                        if once:
                            return 0
                        time.sleep(POLL_SECONDS)
                        continue
                    commit_result(state, name, journal, None)
                if time.monotonic() - baseline_at > 100:
                    baseline = baseline_evaluation(state)
                    baseline_at = time.monotonic()
                if sha256(Path(__file__).read_bytes()).digest() != loaded_source:
                    write_status(state, "reloading_at_checkpoint", baseline, journal, admission_mode=admission_mode)
                    return 0
                reason = admission(master, standalone=standalone)
                case = next_native_case(state, journal, cases)
                if reason:
                    write_status(state, "waiting_for_resources_or_campaign", baseline, journal, reason=reason,
                                 admission_mode=admission_mode)
                elif case:
                    launch(state, case, journal, baseline, admission_mode=admission_mode)
                else:
                    write_status(state, "watching_for_candidate_bound_evidence", baseline, journal,
                                 reason="Native queue checked. Awaiting eligible retries or new candidate-bound evidence.",
                                 admission_mode=admission_mode)
            except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
                write_status(state, "recoverable_hold", baseline, journal, reason=str(exc),
                             admission_mode=admission_mode)
            if once:
                return 0
            time.sleep(POLL_SECONDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "once", "plan", "status"))
    args = parser.parse_args()
    if args.action == "plan":
        print(json.dumps({"baseline_job": BASELINE_JOB, "benchmark_sha256": POLICY_SHA256,
                          "native_cases": case_matrix(), "simultaneous_native_solvers": 1}, indent=2))
        return 0
    if args.action == "status":
        print(json.dumps(read_state(STATE / "status.json", {"phase": "not_started"}), indent=2))
        return 0
    policy = BENCHMARK / "benchmark.v1.json"
    if sha256(policy.read_bytes()).hexdigest() != POLICY_SHA256:
        raise ValueError("The active benchmark differs from the approved dispatch policy")
    STATE.mkdir(parents=True, exist_ok=True)
    return dispatch(STATE, args.action == "once")


if __name__ == "__main__":
    raise SystemExit(main())
