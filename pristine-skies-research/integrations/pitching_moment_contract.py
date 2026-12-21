"""Pinned aerodynamic observations and aircraft trim policy for A-71."""
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

from ps.core import ROOT, canonical, digest, finite, identity, read, utc


LEGACY_CONFIG_PATH = ROOT / "configs" / "pitching_moment.v1.json"
CONFIG_PATH = ROOT / "configs" / "pitching_moment.v2.json"
AIRCRAFT_BENCHMARK_PATH = ROOT.parent / "Pristine_Skies_Benchmark" / "benchmark.v1.json"
FROZEN_AIRCRAFT_BENCHMARK_SHA256 = "7a289e2a62f1f328b9ddbaaabe91e27f00d5b6a9335149cf78842f0ecf4504ae"
LEGACY_CONTRACT_SCHEMA = "pavana-pitching-moment-v1"
CONTRACT_SCHEMA = "pavana-pitching-moment-v2"
PRODUCTION_PITCH_DELTA_LIMIT = 0.005
AIRCRAFT_GATE = {
    "scope": "full_aircraft",
    "reference": "aircraft_center_of_gravity",
    "required_gates": ["trim_control", "mass_CG", "stability_control_margins"],
    "absolute_cm_residual_lt": 0.001,
    "requires_candidate_bound_evidence": True,
}
USER_APPROVAL = {
    "date_pacific": "2026-12-08",
    "decision": "Remove the wing cap and use full-aircraft trim checks",
}
NATIVE_LIFT_TARGETS = (0.30, 0.35, 0.40)
NATIVE_LIFT_TOLERANCE = 0.00002
RESEARCH_ASSIGNMENTS = (
    "baseline_pitch", "sensitivity", "cruise", "takeoff", "landing",
    "pareto", "cg_static_margin", "tail_control", "trim_drag", "validation",
)
EVIDENCE_SCOPE = {"native_isolated_wing", "section_2d", "full_aircraft", "evidence_audit"}
EVIDENCE_STATUS = {"observed", "provisional", "validated", "failed", "blocked"}
PROPOSAL_CHECKS = (
    "independent_aerodynamics", "aircraft_trim", "longitudinal_stability",
    "control_authority", "total_trimmed_drag", "documented_uncertainty", "structural_geometry",
)
PHASES = ("takeoff", "cruise", "approach", "landing")
METHODS = {"A", "B", "C", "D", "E", "F"}
HASH = re.compile(r"[0-9a-f]{64}\Z")


def _production_policy(policy):
    if (
        not isinstance(policy, dict)
        or policy.get("schema") not in {LEGACY_CONTRACT_SCHEMA, CONTRACT_SCHEMA}
        or policy.get("aircraft_benchmark_sha256") != FROZEN_AIRCRAFT_BENCHMARK_SHA256
        or policy.get("allocation") != {"research": 10, "production": 30}
        or tuple(policy.get("research_assignments", ())) != RESEARCH_ASSIGNMENTS
    ):
        raise ValueError("Pitch campaign must use the frozen benchmark and 10/30 logical allocation")
    legacy = policy["schema"] == LEGACY_CONTRACT_SCHEMA
    if legacy:
        if policy.get("production_status") != "approved_existing_screen":
            raise ValueError("Invalid legacy wing-screen policy")
    elif (
        policy.get("production_status") != "approved_full_aircraft_trim"
        or policy.get("user_approval") != USER_APPROVAL
        or policy.get("aircraft_acceptance") != AIRCRAFT_GATE
    ):
        raise ValueError("The production trim policy must match the approved full-aircraft benchmark")
    native = policy.get("approved_native", {})
    if (
        not isinstance(native, dict)
        or native.get("metric") != "max_abs_candidate_cmy_minus_abs_stock_cmy"
        or "max_extra_abs_cmy" not in native
        or native["max_extra_abs_cmy"] != (PRODUCTION_PITCH_DELTA_LIMIT if legacy else None)
        or tuple(native.get("lift_targets", ())) != NATIVE_LIFT_TARGETS
        or native.get("lift_match_tolerance") != NATIVE_LIFT_TOLERANCE
        or native.get("scope") != "native_isolated_wing"
        or native.get("mach") != 0.78
        or native.get("reynolds_reference_chord") != 37086707.29015501
        or native.get("wake") != {"nodes": 8, "iterations": 64, "relaxation": 0.5}
        or native.get("mesh") != [7, 17]
        or native.get("reference_area_m2") != 207.9
        or native.get("reference_chord_m") != 6.0549329844271
        or native.get("solver_reference_x_m") != 19.810580434696003
        or native.get("native_rotational_reference_m") != [19.810580434696003, 0.0, 0.0]
    ):
        raise ValueError("Pitch campaign requires unchanged native measurement conditions and the approved cap policy")
    return native


def load_contract(path=CONFIG_PATH, *, benchmark_path=AIRCRAFT_BENCHMARK_PATH):
    """Load the policy only when the installed full-aircraft benchmark matches its pin."""
    if digest(benchmark_path) != FROZEN_AIRCRAFT_BENCHMARK_SHA256:
        raise ValueError("Full-aircraft benchmark checksum changed")
    policy = read(path)
    _production_policy(policy)
    if policy["schema"] == CONTRACT_SCHEMA:
        requirements = read(benchmark_path)["requirements"]
        if (
            any(gate not in requirements for gate in AIRCRAFT_GATE["required_gates"])
            or requirements["trim_control"]["absolute_cm_residual_lt"] != AIRCRAFT_GATE["absolute_cm_residual_lt"]
            or digest(benchmark_path) != FROZEN_AIRCRAFT_BENCHMARK_SHA256
        ):
            raise ValueError("Aircraft trim policy no longer agrees with the frozen benchmark")
    return policy


def _matched_profile(record, conditions):
    if not isinstance(record, dict) or record.get("status") != "matched":
        return None
    if record.get("scope", "native_isolated_wing") != "native_isolated_wing":
        return None
    if "native_conditions" in record and record["native_conditions"] != conditions:
        return None
    points = record.get("points")
    if not isinstance(points, list) or len(points) != len(NATIVE_LIFT_TARGETS):
        return None
    profile = []
    for target, row in zip(NATIVE_LIFT_TARGETS, points, strict=True):
        if not isinstance(row, dict) or row.get("status") != "matched" or row.get("target_cl") != target:
            return None
        lift = finite(row.get("actual_cl"), "native lift coefficient")
        if abs(lift - target) > NATIVE_LIFT_TOLERANCE:
            return None
        profile.append((finite(row.get("cdiw"), "native induced drag", positive=True),
                        finite(row.get("cmy"), "native CMy")))
    return profile


def screen_native(candidate, stock, *, policy=None):
    """Compare measured wing profiles; only the historical policy imposes a wing cap."""
    if policy is None:
        policy = load_contract()
    native = _production_policy(policy)
    limit = native["max_extra_abs_cmy"]
    condition_fields = (
        "mach", "reynolds_reference_chord", "mesh", "wake",
        "reference_area_m2", "reference_chord_m", "native_rotational_reference_m",
    )
    conditions = {key: native[key] for key in condition_fields}
    result = {
        "scope": "native_isolated_wing", "method": "A" if limit is not None else "E",
        "status": "missing_matched_evidence", "wing_cap_enforced": limit is not None,
        "pitch_pass": None, "max_extra_abs_cmy": None, "max_extra_abs_cmy_limit": limit,
        "full_aircraft_trim_status": "requires_candidate_bound_evidence",
        "mean_induced_drag_ratio_to_stock": None, "points": [], "native_conditions": conditions,
    }
    measured = _matched_profile(candidate, conditions)
    reference = _matched_profile(stock, conditions)
    if measured is None or reference is None:
        return result
    points = []
    for target, (cdiw, cmy), (stock_cdiw, stock_cmy) in zip(NATIVE_LIFT_TARGETS, measured, reference, strict=True):
        points.append({
            "target_cl": target, "cdiw": cdiw, "cmy": cmy, "stock_cmy": stock_cmy,
            "extra_abs_cmy": abs(cmy) - abs(stock_cmy), "drag_ratio_to_stock": cdiw / stock_cdiw,
        })
    maximum = max(point["extra_abs_cmy"] for point in points)
    ratio = sum(point["drag_ratio_to_stock"] for point in points) / len(points)
    return {
        **result, "status": "matched", "pitch_pass": maximum <= limit if limit is not None else None,
        "max_extra_abs_cmy": maximum, "mean_induced_drag_ratio_to_stock": ratio, "points": points,
    }


def screen_section(cm, method, *, lower=None, upper=None, target=None, half_width=None, uncertainty=None):
    """Evaluate a signed two-dimensional quarter-chord research constraint."""
    if method not in {"B", "C", "D", "F"}:
        raise ValueError("Use native Method A or an independently evaluated aircraft Method E")
    result = {
        "method": method, "scope": "section_2d_quarter_chord_nose_up_positive", "status": "missing",
        "research_only": True, "cm": cm, "lower": None, "upper": None,
        "point_pass": None, "uncertainty_buffered_pass": None, "violation": None,
    }
    if cm is None:
        return result
    cm = finite(cm, "signed section quarter-chord coefficient")
    if method == "F":
        return {**result, "status": "unconstrained_control", "violation": 0.0}
    if method == "B":
        if target is None or half_width is None:
            return result
        target = finite(target, "target Cm")
        half_width = finite(half_width, "target half-width")
        if half_width < 0:
            raise ValueError("Target half-width must be nonnegative")
        lower, upper = target - half_width, target + half_width
    elif lower is None or (method == "D" and upper is None):
        return result
    lower = finite(lower, "minimum signed Cm")
    upper = None if method == "C" else finite(upper, "maximum signed Cm")
    if upper is not None and upper < lower:
        raise ValueError("Signed Cm envelope is inverted")
    excess = max(0.0, lower - cm, 0.0 if upper is None else cm - upper)
    buffered = None
    if uncertainty is not None:
        uncertainty = finite(uncertainty, "Cm uncertainty")
        if uncertainty < 0:
            raise ValueError("Cm uncertainty must be nonnegative")
        buffered = cm - uncertainty >= lower and (upper is None or cm + uncertainty <= upper)
    return {
        **result, "status": "provisional_research_comparison", "cm": cm, "lower": lower, "upper": upper,
        "point_pass": excess == 0, "uncertainty_buffered_pass": buffered, "violation": excess,
    }


def _is_sha256(value):
    return isinstance(value, str) and HASH.fullmatch(value) is not None


def _artifact(receipt, *, load=False):
    """Open only locally pinned artifacts, checking their digest before and after reading."""
    if not isinstance(receipt, dict) or not _is_sha256(receipt.get("sha256")):
        raise ValueError("Evidence must include an artifact path and SHA-256")
    path = receipt.get("path")
    if not isinstance(path, str) or not Path(path).is_absolute():
        raise ValueError("Evidence path must be absolute")
    if digest(path) != receipt["sha256"]:
        raise ValueError("Evidence artifact does not match its declared hash")
    if not load:
        return None
    document = read(path)
    if digest(path) != receipt["sha256"] or not isinstance(document, dict):
        raise ValueError("Evidence artifact changed during validation or is not an object")
    return document


def _validation_binding(record):
    return identity({key: value for key, value in record.items() if key != "validation"})


def _validate_record(record):
    if not isinstance(record, dict):
        raise ValueError("Research record must be an object")
    for key in ("run_id", "assignment"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise ValueError(f"Research record is missing {key}")
    if record.get("status") not in EVIDENCE_STATUS or record.get("scope") not in EVIDENCE_SCOPE:
        raise ValueError("Research record has an unknown status or physics scope")
    if record.get("group") not in {"research", "production"} or record.get("method") not in METHODS:
        raise ValueError("Research record group or constraint method is invalid")
    if record["group"] == "production" and record["method"] not in {"A", "E"}:
        raise ValueError("Production records must use legacy Method A or approved Method E")
    if record.get("benchmark_sha256") != FROZEN_AIRCRAFT_BENCHMARK_SHA256:
        raise ValueError("Research record belongs to a different aircraft benchmark")
    candidate = record.get("candidate_sha256")
    if not _is_sha256(candidate) and (record["status"] != "blocked" and record["scope"] != "evidence_audit"):
        raise ValueError("Solver evidence must be bound to a candidate geometry hash")
    if not isinstance(record.get("result"), dict):
        raise ValueError("Research outcome must be an object")
    if record["scope"] != "full_aircraft" and record["result"].get("full_aircraft_feasible") is True:
        raise ValueError("Only complete-aircraft evidence can claim aircraft feasibility")
    if record.get("source") is not None or record["status"] != "blocked":
        source = record.get("source")
        source_path = source.get("path", "") if isinstance(source, dict) else ""
        declared = _artifact(source, load=isinstance(source_path, str) and Path(source_path).suffix.casefold() == ".json")
        if declared is not None:
            for key in ("run_id", "candidate_sha256", "benchmark_sha256"):
                if key in declared and declared[key] != record.get(key):
                    raise ValueError(f"Source receipt {key} does not match this record")
    if record["status"] == "validated":
        proof = _artifact(record.get("validation"), load=True)
        if (
            proof.get("schema") != "pavana-pitching-independent-replay-v1"
            or proof.get("record_sha256") != _validation_binding(record)
            or proof.get("benchmark_sha256") != FROZEN_AIRCRAFT_BENCHMARK_SHA256
            or not _is_sha256(candidate)
            or proof.get("candidate_sha256") != candidate
            or proof.get("scope") != record["scope"]
            or proof.get("independent_replay") is not True
            or proof.get("status") != "verified"
        ):
            raise ValueError("Independent replay does not match this research result")
    elif record.get("validation") is not None:
        raise ValueError("Provisional and failed records cannot carry validated replay metadata")


def store_record(database, record):
    """Append an immutable record. Identical retry payloads reuse the existing receipt."""
    _validate_record(record)
    payload = canonical(record)
    record_hash = identity(record)
    database = Path(database)
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database, timeout=30)) as connection, connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS pitch_evidence (
                record_sha256 TEXT PRIMARY KEY,
                group_name TEXT NOT NULL,
                method TEXT NOT NULL,
                status TEXT NOT NULL,
                committed_utc TEXT NOT NULL,
                record_json TEXT NOT NULL
            )
        """)
        connection.execute(
            "INSERT OR IGNORE INTO pitch_evidence VALUES (?, ?, ?, ?, ?, ?)",
            (record_hash, record["group"], record["method"], record["status"], utc(), payload),
        )
        committed = connection.execute(
            "SELECT record_json FROM pitch_evidence WHERE record_sha256=?", (record_hash,)
        ).fetchone()
        if committed is None or committed[0] != payload:
            raise RuntimeError("Committed research evidence conflicts with its recorded identity")
    return record_hash


def read_validated(database, *, policy=None):
    """Return independently replayed native observations for geometry nomination only."""
    if policy is None:
        policy = load_contract(LEGACY_CONFIG_PATH)
    native_policy = _production_policy(policy)
    database = Path(database)
    if not database.is_file():
        return []
    usable = []
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as connection:
        table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pitch_evidence'"
        ).fetchone()
        if table is None:
            return []
        rows = connection.execute(
            "SELECT record_sha256,record_json FROM pitch_evidence "
            "WHERE status='validated' AND group_name='research' AND method IN ('A','E') "
            "ORDER BY committed_utc,record_sha256"
        )
        for record_hash, payload in rows:
            record = json.loads(payload)
            if identity(record) != record_hash:
                raise ValueError("Stored research record identity is invalid")
            _validate_record(record)
            if record["scope"] != "native_isolated_wing":
                continue
            proof = _artifact(record["validation"], load=True)
            native = screen_native(proof.get("native_candidate"), proof.get("native_stock"), policy=policy)
            if native["status"] == "matched" and (
                native_policy["max_extra_abs_cmy"] is None or native["pitch_pass"] is True
            ):
                usable.append({
                    "record_sha256": record_hash, "record": record, "native_screen": native,
                    "permitted_use": "geometry_nomination_or_surrogate_evaluation",
                })
    return usable


def review_proposal(proposal, approval=None):
    """Record independent checks and explicit approval without changing any active benchmark."""
    if not isinstance(proposal, dict) or proposal.get("benchmark_sha256") != FROZEN_AIRCRAFT_BENCHMARK_SHA256:
        raise ValueError("Pitch proposal must reference the frozen aircraft benchmark")
    version = proposal.get("version")
    if not isinstance(version, str) or not version.strip() or version in {LEGACY_CONTRACT_SCHEMA, CONTRACT_SCHEMA}:
        raise ValueError("A pitch proposal requires its own version")
    candidate = proposal.get("candidate_sha256")
    bounds = proposal.get("flight_envelopes", {})
    if not isinstance(bounds, dict):
        raise ValueError("Proposed flight envelopes must be keyed by phase")
    evidence = proposal.get("evidence", {})
    if not isinstance(evidence, dict):
        raise ValueError("Independent check artifacts must be keyed by check")
    proposal_hash = identity({key: value for key, value in proposal.items() if key != "evidence"})
    missing = []
    for name in PHASES:
        phase = bounds.get(name)
        if phase is None:
            missing.append(f"{name}_envelope")
            continue
        if not isinstance(phase, dict) or any(phase.get(k) is None for k in ("cm_min", "cm_max", "numerical_tolerance", "uncertainty")):
            missing.append(f"{name}_envelope")
            continue
        conditions = phase.get("conditions")
        if not isinstance(conditions, dict) or any(conditions.get(k) is None for k in ("mach", "reynolds", "target_cl", "configuration")):
            missing.append(f"{name}_flight_conditions")
            continue
        if (
            finite(conditions["mach"], "proposed flight Mach") < 0
            or not isinstance(conditions["configuration"], str) or not conditions["configuration"].strip()
        ):
            raise ValueError(f"Invalid proposed {name} flight conditions")
        finite(conditions["reynolds"], "proposed flight Reynolds number", positive=True)
        finite(conditions["target_cl"], "proposed reference lift coefficient")
        if (
            phase.get("reference") not in {"section_quarter_chord_nose_up_positive", "aircraft_cg_nose_up_positive"}
            or finite(phase["cm_min"], "proposed minimum Cm") > finite(phase["cm_max"], "proposed maximum Cm")
            or finite(phase["numerical_tolerance"], "proposed solver tolerance") < 0
            or finite(phase["uncertainty"], "proposed Cm uncertainty") < 0
        ):
            raise ValueError(f"Invalid proposed {name} pitch envelope")
    if not _is_sha256(candidate):
        missing.append("candidate_identity")
    for name in PROPOSAL_CHECKS:
        if name not in evidence:
            missing.append(name)
            continue
        proof = _artifact(evidence[name], load=True)
        if (
            proof.get("schema") != "pavana-pitching-proposal-check-v1"
            or proof.get("name") != name
            or proof.get("proposal_sha256") != proposal_hash
            or proof.get("candidate_sha256") != candidate
            or proof.get("benchmark_sha256") != FROZEN_AIRCRAFT_BENCHMARK_SHA256
            or proof.get("status") != "verified_pass"
        ):
            raise ValueError(f"Independent proposal evidence is invalid for {name}")
    approved = False
    if approval is not None:
        document = _artifact(approval, load=True)
        if (
            document.get("schema") != "pavana-pitching-explicit-approval-v1"
            or document.get("proposal_sha256") != proposal_hash
            or document.get("approved_by_user") is not True
            or not isinstance(document.get("approval_message_id"), str)
            or not document["approval_message_id"].strip()
        ):
            raise ValueError("Explicit approval does not match the independently reviewed proposal")
        approved = not missing
    if missing:
        status = "provisional_or_unverified"
    elif approved:
        status = "independently_validated_explicitly_approved"
    else:
        status = "independently_validated_awaiting_approval"
    return {
        "schema": "pavana-pitching-proposal-review-v1", "proposal_sha256": proposal_hash,
        "status": status, "missing": missing, "approved_for_separate_manual_adoption": approved,
        "active_production_benchmark_changed": False,
    }

