"""Read committed native aircraft diagnoses for the local advisory backlog."""

from collections import defaultdict
from hashlib import sha256
import json
import re

from ps.core import identity, read
from . import qwen_review


def brief(value, size):
    if not isinstance(value, str):
        return None
    clean = re.sub(r"[A-Za-z]:[\\/][^\s'\"]+", "[local path]", " ".join(value.split()))
    clean = clean.encode("ascii", "replace").decode("ascii")
    return clean if len(clean) <= size else clean[:size - 3] + "..."


def boolean(value):
    return value if type(value) is bool else None


def committed_case(path, directory, reference):
    if not path.resolve().is_relative_to(directory):
        return None
    try:
        source = path.read_bytes()
        record = json.loads(source.decode("utf-8-sig"))
        run_id = record.get("evaluation_id", "")
        calls = record.get("solver_calls")
        if (record.get("fidelity") not in ("native", "full") or type(calls) is not int or calls <= 0
                or not isinstance(run_id, str) or not re.fullmatch(r"[a-f0-9]{64}", run_id)
                or path.parent.name != run_id[:20]):
            return None
        # Verify the evaluation identity and that we are attaching the bytes just inspected.
        if qwen_review.find_run(run_id) != record:
            return None
        reviewed = qwen_review.describe(record, reference, fixture=False)
        aero = record.get("aero") or {}
        point = qwen_review.cruise_point(aero)
        flight = point.get("flight") or aero.get("flight") or {}
        targets = [qwen_review.finite(case.get("target_cl")) for case in (aero.get("cases") or [])[:3]]
    except (OSError, ValueError, AttributeError, TypeError, KeyError):
        return None

    has_history = point.get("history_accepted") is True
    status = reviewed["solver_status"]
    coefficients = reviewed["coefficients"]
    detail = brief(reviewed["solver_detail"], 175)
    diagnostic = brief(reviewed["failure_detail"], 115)
    if status == "native_failure":
        rank, role = 0, "red_team"
    elif not has_history and (coefficients["cl"] is None or (coefficients["induced_drag_cd"] or 0) < 0):
        rank, role = 1, "red_team"
    elif not has_history:
        rank, role = 2, "twist"
    elif reviewed["solver_accepted"] is not True:
        rank, role = 3, "planform"
    else:
        rank, role = 4, "forward"

    mesh = reviewed["aero_basis"]["mesh"]
    facts = {
        "run_id": run_id,
        "family": brief(record.get("family"), 44),
        "design": brief(record.get("design_id"), 55),
        "study_scope": "Archived native numerical diagnostic. Coefficients may be from a rejected point.",
        "fidelity": record["fidelity"],
        "native_solver_calls": calls,
        "evaluation_status": brief(record.get("status"), 55),
        "aerodynamics_status": brief(aero.get("status"), 44),
        "solver_status": brief(status, 44),
        "iteration_history_accepted": boolean(point.get("history_accepted")),
        "aerodynamic_result_accepted": reviewed["solver_accepted"],
        "aircraft_verified_feasible": boolean(reviewed["verified_feasible"]),
        "solver_detail": detail,
        "study_detail": diagnostic,
        "flight_mach": qwen_review.finite(flight.get("mach")),
        "altitude_m": qwen_review.finite(flight.get("altitude_m")),
        "mesh": mesh[:2] if isinstance(mesh, (list, tuple)) and all(type(x) is int for x in mesh[:2]) else None,
        "trim_target_cl": [value for value in targets if value is not None] or None,
        "selected_point_alpha_deg": qwen_review.finite(point.get("alpha_deg")),
        "selected_point_incidence_deg": qwen_review.finite(point.get("incidence_deg")),
        "selected_point_cl": coefficients["cl"],
        "selected_point_induced_drag_cd": coefficients["induced_drag_cd"],
        "selected_point_total_drag_cd": coefficients["total_drag_cd"],
        "selected_point_pitch_cm": coefficients["pitch_cm"],
        "modeled_mission_burned_block_fuel_kg": reviewed["mission"]["burned_block_fuel_kg"],
    }
    evidence_identity = identity({key: value for key, value in facts.items() if key != "run_id"})
    return rank, evidence_identity, {"run_id": run_id, "artifact_sha256": sha256(source).hexdigest(),
                                     "role": role, "facts": facts}


def iter_archived_cases(limit: int = 32) -> list[dict]:
    """Choose identity-checked native runs, alternating aircraft families."""
    if type(limit) is not int or limit < 0:
        raise ValueError("Archive case limit must be a nonnegative integer")
    if not limit:
        return []
    directory = qwen_review.EVALUATIONS.resolve()
    reference = read(qwen_review.REFERENCE)
    found = []
    for path in directory.glob("*/result.json"):
        result = committed_case(path, directory, reference)
        if result is not None:
            found.append(result)

    families = defaultdict(list)
    seen = set()
    for _, evidence_id, case in sorted(found, key=lambda item: (item[0], item[2]["run_id"])):
        if evidence_id not in seen:
            families[case["facts"]["family"]].append(case)
            seen.add(evidence_id)

    selected = []
    for index in range(max((len(rows) for rows in families.values()), default=0)):
        for rows in families.values():
            if index < len(rows):
                selected.append(rows[index])
                if len(selected) == limit:
                    return selected
    return selected
