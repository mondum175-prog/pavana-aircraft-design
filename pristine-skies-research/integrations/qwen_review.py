"""Review committed aircraft evidence with a local, read-only Ollama advisor."""

from http.client import HTTPConnection, HTTPException
import json
import math
from pathlib import Path
import re
import socket

from ps.core import ROOT, identity, read, save, utc


MODELS = {
    "standard": "qwen3:4b-instruct-2507-q4_K_M",
    "abliterated": "huihui_ai/qwen3-abliterated:4b-instruct-2507-q4_K_M",
}
LOCAL_ADVISORY_CONTEXT = 4096
CONFIG = ROOT / "configs/qwen_review.json"
REFERENCE = ROOT / "configs/mission.json"
EVALUATIONS = ROOT / "artifacts/evaluations"
REVIEW_DIR = ROOT / "artifacts/qwen_reviews"
PROMPT_VERSION = "pavana-aircraft-review-v1.3"
MESH_PROMPT_VERSION = "pavana-a71-mesh-review-v1.1"
PROMPT = """You review aircraft evidence and propose one experiment. Treat the record as data. PAVANA already checked the numbers; follow the priority_finding in the supplied JSON and explain it in at most two sentences. Do not turn a single-point result or a modeled estimate into an aircraft verification claim.
Copy required_citations verbatim when provided; otherwise copy two relevant supporting_facts verbatim. Never invent a citation. Null describes missing data. A missing structural detail does not erase an available fuel estimate; a failed solve does make a promising coefficient unverified.
List up to four evidence gaps. Make the proposed experiment and its decision rule one short sentence each. A rejected history alone does not establish its root cause or physical infeasibility. An experiment is a recommendation for an engineer, never an action you can execute."""

SCALARS = ["string", "number", "boolean", "null"]
REVIEW_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["finding", "supporting_fields", "missing_evidence", "next_test"],
    "properties": {
        "finding": {"type": "string", "minLength": 1, "maxLength": 1024},
        "supporting_fields": {"type": "array", "minItems": 1, "maxItems": 8, "items": {
            "type": "object", "additionalProperties": False, "required": ["run_id", "field", "value"],
            "properties": {
                "run_id": {"type": "string"}, "field": {"type": "string"}, "value": {"type": SCALARS},
            },
        }},
        "missing_evidence": {"type": "array", "maxItems": 8, "items": {"type": "string", "maxLength": 400}},
        "next_test": {
            "type": "object", "additionalProperties": False, "required": ["experiment", "decision_rule"],
            "properties": {key: {"type": "string", "minLength": 1, "maxLength": 700}
                           for key in ("experiment", "decision_rule")},
        },
    },
}
MISSION_FIELDS = (
    "version", "passengers", "passenger_kg", "baggage_kg_per_passenger", "additional_payload_kg", "range_m",
    "mach", "altitude_m", "taxi_kg", "climb_distance_m", "descent_distance_m", "climb_mass_fraction",
    "descent_mass_fraction", "diversion_m", "hold_s", "contingency_fraction", "airport",
)
DIAGNOSTIC_FIELDS = (
    "scope", "strict_gap_limit_fraction", "low_target_cl", "low_gap_percent", "low_strict_gap_pass",
    "low_medium_cdiw", "low_fine_cdiw", "low_signed_loads_pass", "middle_target_cl", "middle_gap_percent",
    "middle_strict_gap_pass", "middle_medium_cdiw", "middle_fine_cdiw", "middle_signed_loads_pass",
    "high_target_cl", "high_status", "high_gap_fraction", "high_strict_gap_pass", "selected_mesh",
    "selected_target_specific_trim_pass", "selected_raw_generic_screen_accepted", "altitude_status",
    "selected_reynolds_cref", "wake_iterations", "wake_relaxation", "wake_nodes",
)


class ReviewError(ValueError):
    pass


def finite(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def select_fields(mapping, keys):
    return {key: mapping.get(key) for key in keys}


def cruise_point(aero):
    # Match the pipeline summary's CL=0.35 choice. A failed trim can retain a final point.
    points = list(aero.get("points") or [])
    for case in aero.get("cases") or []:
        if case.get("accepted") is False:
            trace = case.get("points") or []
            rejected = trace[-1] if trace else case.get("point")
            if isinstance(rejected, dict):
                points.append(rejected)
    return min(points, key=lambda point: abs(point["cl"] - .35) if finite(point.get("cl")) is not None
               else math.inf, default={})


def describe(record, reference, fixture):
    run_id = record.get("evaluation_id")
    if not isinstance(run_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,96}", run_id):
        raise ReviewError("Evaluation run ID is absent or invalid")
    inputs = record.get("inputs") or {}
    if not inputs or (not fixture and not re.fullmatch(r"[0-9a-f]{64}", run_id)):
        raise ReviewError("Expected a committed PAVANA aircraft evaluation")
    mission = inputs.get("mission") or {}
    mission_scope = select_fields(mission, MISSION_FIELDS)
    payload_components = [finite(mission.get(k)) for k in ("passenger_kg", "baggage_kg_per_passenger", "additional_payload_kg")]
    passengers = finite(mission.get("passengers"))
    payload = (passengers * sum(payload_components[:2]) + payload_components[2]
               if passengers is not None and None not in payload_components else None)
    geometry = record.get("geometry") or {}
    geo_reference = geometry.get("reference") or {}
    aero = record.get("aero") or {}
    point = cruise_point(aero)
    flight = (point.get("flight") or aero.get("flight") or {}) if point else {}
    sizing = record.get("sizing") or {}
    box = sizing.get("box") or {}
    coupled = sizing.get("coupled") or {}
    loading = coupled.get("loading") or {}
    fuel = sizing.get("mission") or {}
    wing = coupled.get("structure") or box
    solver_ok = (record.get("status") == "Completed study" and aero.get("status") == "Estimated"
                 and point.get("status") == "completed" and point.get("history_accepted") is True)
    result = {
        "run_id": run_id, "design_id": record.get("design_id"), "family": record.get("family"),
        "geometry_revision": geometry.get("geometry_revision"), "geometry_sha256": geometry.get("model_sha256"),
        "intended_design_change": {"experiment": inputs.get("experiment"), "parameters": inputs.get("parameters")},
        "evaluation_status": record.get("status"), "aero_status": aero.get("status"),
        "solver_status": point.get("status"), "solver_accepted": solver_ok,
        "failure_detail": record.get("error") or aero.get("reason") or point.get("error"),
        "solver_detail": point.get("error"),
        "verified_feasible": record.get("verified_feasible"),
        "flight": select_fields(flight, ("mach", "altitude_m", "density_kg_m3", "speed_m_s", "viscosity_Pa_s")),
        "reference_area_m2": finite(geo_reference.get("Sref_m2")),
        "reference_chord_m": finite(geo_reference.get("MAC_m")),
        "aero_basis": {"method": aero.get("method"), "parasite_basis": (aero.get("parasite") or {}).get("basis"),
                       "solver_sha256": (inputs.get("solver") or {}).get("vspaero.exe"),
                       "mesh": point.get("mesh") or aero.get("mesh"), "solver_settings": inputs.get("solver_settings")},
        "coefficients": {key: finite(point.get(source)) for key, source in
                         (("cl", "cl"), ("induced_drag_cd", "cdiw"), ("total_drag_cd", "cd_total"), ("pitch_cm", "cmy"))},
        "trim": select_fields(point, ("alpha_deg", "incidence_deg", "pitch_residual", "lift_residual", "cg_x_m")),
        "mass": {"structural_box_mass_kg": finite(wing.get("mainwing_mass_kg")), "oew_kg": finite(fuel.get("oew_kg")),
                 "takeoff_mass_kg": finite(fuel.get("takeoff_mass_kg")), "payload_kg": payload},
        "constraints": {"geometry": record.get("geometry_constraints"), "structural_screen": box.get("screen_pass"),
                        "tank_shortfall_kg": finite(loading.get("shortfall_kg")), "unresolved": record.get("unresolved")},
        "mission": {
            "version": mission.get("version"), "passengers": passengers, "range_nmi": mission["range_m"] / 1852
            if finite(mission.get("range_m")) is not None else None,
            "reference_mission": all(mission_scope[k] is not None for k in MISSION_FIELDS)
            and identity(mission_scope) == identity(select_fields(reference, MISSION_FIELDS)),
            "protocol_sha256": identity(mission_scope), "burned_block_fuel_kg": finite(fuel.get("burned_block_fuel_kg")),
            "reserve_carried_kg": finite(fuel.get("carried_reserve_fuel_kg")),
            "mass_closure_converged": coupled.get("converged", fuel.get("mass_closure_converged")),
            "propulsion_method": fuel.get("propulsion_method"),
        },
    }
    if record.get("diagnostic"):
        result["diagnostic"] = select_fields(record["diagnostic"], DIAGNOSTIC_FIELDS)
    return result


def close(a, b, tolerance):
    return finite(a) is not None and finite(b) is not None and abs(a - b) <= tolerance


def compare(candidate, baseline):
    drag = {"eligible": False, "reasons": [], "baseline_cd": None, "candidate_cd": None,
            "saving_cd": None, "saving_pct": None}
    fuel = {"eligible": False, "reasons": [], "baseline_kg": None, "candidate_kg": None,
            "saving_kg": None, "saving_pct": None}
    if baseline is None:
        drag["reasons"].append("No compatible baseline record supplied")
        fuel["reasons"].append("No compatible baseline record supplied")
        return {"drag": drag, "fuel": fuel}
    left, right = baseline, candidate
    if not (left["solver_accepted"] and right["solver_accepted"]):
        drag["reasons"].append("Both cruise solver results must be accepted")
        fuel["reasons"].append("Both cruise solver results must be accepted")
    tolerances = {"mach": .0005, "altitude_m": 1.0, "density_kg_m3": .0005,
                  "speed_m_s": .1, "viscosity_Pa_s": 1e-8}
    if not all(close(left["flight"][key], right["flight"][key], tol) for key, tol in tolerances.items()):
        drag["reasons"].append("Cruise flight conditions differ or are missing")
    if not close(left["coefficients"]["cl"], right["coefficients"]["cl"], .003):
        drag["reasons"].append("Cruise lift coefficients differ or are missing")
    if not close(left["reference_area_m2"], right["reference_area_m2"], 1e-6) or (left["reference_area_m2"] or 0) <= 0:
        drag["reasons"].append("Reference areas differ or are missing")
    # Even at equal Mach and altitude a different reference chord changes the reported Reynolds basis.
    if not close(left["reference_chord_m"], right["reference_chord_m"], .001) or (left["reference_chord_m"] or 0) <= 0:
        drag["reasons"].append("Reference chords differ or are missing")
    required_aero = ("method", "parasite_basis", "solver_sha256", "mesh")
    if left["aero_basis"] != right["aero_basis"] or not all(left["aero_basis"][key] for key in required_aero):
        drag["reasons"].append("Drag method, solver, mesh or reference convention differs or is missing")
    drag["baseline_cd"], drag["candidate_cd"] = [run["coefficients"]["total_drag_cd"] for run in (left, right)]
    if any(value is None or value <= 0 for value in (drag["baseline_cd"], drag["candidate_cd"])):
        drag["reasons"].append("Both positive cruise drag coefficients are required")
    if not drag["reasons"]:
        drag["eligible"] = True
        delta = drag["baseline_cd"] - drag["candidate_cd"]
        drag["saving_cd"] = round(delta, 12)
        drag["saving_pct"] = round(100 * delta / drag["baseline_cd"], 8)

    missions = [run["mission"] for run in (left, right)]
    fuel["baseline_kg"], fuel["candidate_kg"] = [mission["burned_block_fuel_kg"] for mission in missions]
    if not all(m["reference_mission"] for m in missions) or missions[0]["protocol_sha256"] != missions[1]["protocol_sha256"]:
        fuel["reasons"].append("Both runs must use the same PAVANA 180-passenger, 3,000-nmi reference mission")
    if not all(run["verified_feasible"] is True for run in (left, right)):
        fuel["reasons"].append("Both designs need verified feasibility")
    if not all(m["mass_closure_converged"] is True for m in missions):
        fuel["reasons"].append("Both mission mass closures must be converged")
    if not missions[0]["propulsion_method"] or missions[0]["propulsion_method"] != missions[1]["propulsion_method"]:
        fuel["reasons"].append("A comparable propulsion and fuel model is missing")
    if any(value is None or value <= 0 for value in (fuel["baseline_kg"], fuel["candidate_kg"])):
        fuel["reasons"].append("Both positive burned block fuel estimates are required")
    if not fuel["reasons"]:
        fuel["eligible"] = True
        delta = fuel["baseline_kg"] - fuel["candidate_kg"]
        fuel["saving_kg"] = round(delta, 8)
        fuel["saving_pct"] = round(100 * delta / fuel["baseline_kg"], 8)
    return {"drag": drag, "fuel": fuel}


def make_payload(record, baseline=None, fixture=False):
    reference = read(REFERENCE)
    candidate = describe(record, reference, fixture)
    parent = describe(baseline, reference, fixture) if baseline is not None else None
    compared = compare(candidate, parent)
    facts = []
    for run in (candidate, parent):
        if run is None:
            continue
        values = select_fields(run, ("evaluation_status", "aero_status", "solver_status", "solver_accepted",
                                     "failure_detail", "verified_feasible", "reference_area_m2"))
        values.update({"flight." + key: val for key, val in run["flight"].items() if key in ("mach", "altitude_m")})
        for section in ("coefficients", "mass", "mission"):
            values.update({section + "." + key: val for key, val in run[section].items()
                           if key != "protocol_sha256"})
        values["constraints.tank_shortfall_kg"] = run["constraints"]["tank_shortfall_kg"]
        values.update({"diagnostic." + key: value for key, value in run.get("diagnostic", {}).items()})
        facts.extend({"run_id": run["run_id"], "field": field, "value": value} for field, value in values.items())
    for metric, outcome in compared.items():
        facts.extend({"run_id": candidate["run_id"], "field": f"comparison.{metric}.{key}", "value": value}
                     for key, value in outcome.items() if key.startswith("saving_") and value is not None)
    classification = "synthetic_fixture" if fixture else "pavana_aircraft_evaluation"
    if not fixture and "diagnostic" in candidate:
        classification = "pavana_a71_mesh_diagnostic"
    fuel, drag = compared["fuel"], compared["drag"]
    required_citations = []
    if fuel["eligible"]:
        priority = (f"The matched-mission estimate went from {fuel['baseline_kg']:g} kg to {fuel['candidate_kg']:g} kg, "
                    f"an estimated saving of {fuel['saving_kg']:g} kg ({fuel['saving_pct']:g}%). The paired records "
                    "do not establish the cause. Do not attribute the difference to any design variable or mechanism, "
                    "even when that variable differs between the records. This is an estimate, not measured fuel.")
        required_citations = [{"run_id": run["run_id"], "field": "mission.burned_block_fuel_kg",
                               "value": run["mission"]["burned_block_fuel_kg"]} for run in (parent, candidate)]
    elif drag["eligible"]:
        priority = (f"The matched modeled cruise coefficient changed from {drag['baseline_cd']:g} to {drag['candidate_cd']:g}, "
                    f"a difference of {drag['saving_pct']:g}%. Fuel savings are unverified. Identify any missing structural mass "
                    "and block fuel, and do not infer fuel from cruise drag.")
    elif "diagnostic" in candidate:
        diagnostic = candidate["diagnostic"]
        limit_pct = 100 * diagnostic["strict_gap_limit_fraction"]
        low = diagnostic["low_gap_percent"]
        middle = diagnostic["middle_gap_percent"]
        priority = (f"The low-lift gap is {low:.5f}%, which exceeds the strict {limit_pct:g}% limit by "
                    f"{low - limit_pct:.5f} percentage points. The middle-lift gap is {middle:.5f}% and passes. "
                    "The high-lift pair is missing. Whole-aircraft trim and fuel are unverified. In the next test, "
                    "preserve the required 19x49 versus 25x65 comparison and the existing thresholds.")
    elif (candidate["evaluation_status"] == "Evaluation failed" or candidate["solver_status"] == "native_failure"
          or candidate["aero_status"] == "Unverified"):
        priority = ("The candidate evaluation failed or was rejected. Use its recorded reason when available. Drag "
                    "improvement and fuel savings are unverified. Any candidate drag value is an unverified diagnostic. "
                    "Treat the baseline's solver status separately from the candidate's solver status.")
    else:
        priority = "Report what was actually evaluated and the missing evidence before a drag or fuel comparison."
    return {"classification": classification, "priority_finding": priority, "required_citations": required_citations,
            "units": "SI except range_nmi, angles in degrees, and dimensionless coefficients and Mach",
            "candidate": candidate, "baseline": parent, "comparison": compared, "supporting_facts": facts}


def schema_for(payload):
    # Constrain identity strings at decoding time and verify exact field/value pairs afterward.
    schema = json.loads(json.dumps(REVIEW_SCHEMA))
    reference = schema["properties"]["supporting_fields"]["items"]["properties"]
    reference["run_id"]["enum"] = sorted({fact["run_id"] for fact in payload["supporting_facts"]})
    reference["field"]["enum"] = sorted({fact["field"] for fact in payload["supporting_facts"]})
    required = payload["required_citations"]
    if required:
        schema["properties"]["supporting_fields"] = {
            "type": "array", "minItems": len(required), "maxItems": len(required),
            "items": {"anyOf": [{"type": "object", "additionalProperties": False, "required": list(fact),
                                 "properties": {key: {"enum": [value]} for key, value in fact.items()}}
                                for fact in required]},
        }
    return schema


def unique_object(pairs):
    value = dict(pairs)
    if len(pairs) != len(value):
        raise ReviewError("Duplicate response keys")
    return value


def text_field(value, max_length):
    return type(value) is str and bool(value.strip()) and len(value) <= max_length


def value_matches(actual, expected):
    if type(expected) in (int, float):
        return finite(actual) is not None and actual == expected
    return type(actual) is type(expected) and actual == expected


def validate_response(content, payload):
    result = json.loads(content, object_pairs_hook=unique_object)
    if type(result) is not dict or set(result) != set(REVIEW_SCHEMA["required"]):
        raise ReviewError("Four review fields required")
    if not text_field(result["finding"], 1024):
        raise ReviewError("Invalid finding")
    followup = result["next_test"]
    if type(followup) is not dict or set(followup) != {"experiment", "decision_rule"} or not all(
            text_field(value, 700) for value in followup.values()):
        raise ReviewError("One follow-up experiment and decision rule required")
    missing = result["missing_evidence"]
    if type(missing) is not list or len(missing) > 8 or not all(text_field(item, 400) for item in missing):
        raise ReviewError("Invalid missing evidence")
    if not payload["comparison"]["fuel"]["eligible"] and not missing:
        raise ReviewError("Missing fuel evidence must be identified")
    facts = {(fact["run_id"], fact["field"]): fact["value"] for fact in payload["supporting_facts"]}
    fields = result["supporting_fields"]
    if type(fields) is not list or not 1 <= len(fields) <= 8:
        raise ReviewError("At least one grounded observation required")
    seen = set()
    for fact in fields:
        if type(fact) is not dict or set(fact) != {"run_id", "field", "value"} or not all(
                isinstance(fact[key], str) for key in ("run_id", "field")):
            raise ReviewError("Malformed supporting field")
        key = (fact["run_id"], fact["field"])
        if key in seen or key not in facts or not value_matches(fact["value"], facts[key]):
            raise ReviewError(f"Unsupported or repeated citation: {key[0]} {key[1]}")
        seen.add(key)
    if payload["comparison"]["fuel"]["eligible"]:
        for run in (payload["candidate"], payload["baseline"]):
            if (run["run_id"], "mission.burned_block_fuel_kg") not in seen:
                raise ReviewError("Matched fuel reviews must cite the two run-level fuel inputs")
    return result


def chat(request, timeout, *, port=11434):
    # Direct IPv4 loopback only. There is no proxy, redirect or remote endpoint fallback.
    if port not in (11434, 11435):
        raise ReviewError("Invalid local Ollama port")
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", "/api/chat", json.dumps(request, allow_nan=False).encode("utf-8"),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        body = response.read(131073)
        if len(body) > 131072:
            raise ReviewError("Local response exceeded 128 KiB")
        if response.status != 200:
            raise ReviewError(f"Ollama returned HTTP {response.status}: {body[:400].decode(errors='replace')}")
        result = json.loads(body, object_pairs_hook=unique_object)
        if type(result) is not dict or result.get("done") is not True or result.get("done_reason") == "length":
            raise ReviewError("Incomplete Ollama response")
        if result.get("model") != request["model"]:
            raise ReviewError("Ollama model tag does not match the request")
        return result
    finally:
        conn.close()


def review_record(record, baseline=None, model="standard", fixture=False, refresh=False, review_dir=REVIEW_DIR):
    if model not in MODELS:
        raise ReviewError(f"Unknown configured Qwen model choice: {model}")
    config = read(CONFIG)
    payload = make_payload(record, baseline, fixture)
    messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": json.dumps(payload, allow_nan=False)}]
    request = {"model": MODELS[model], "messages": messages, "format": schema_for(payload), "think": False,
               "stream": False, "options": config["generation"], "keep_alive": "5m"}
    prompt_version = MESH_PROMPT_VERSION if payload["classification"] == "pavana_a71_mesh_diagnostic" else PROMPT_VERSION
    key = identity({"prompt_version": prompt_version, "request": request})
    run_id = payload["candidate"]["run_id"]
    output = Path(review_dir) / run_id / f"{model}-{key[:20]}.json"
    if not refresh and output.is_file():
        prior = read(output)
        if prior.get("status") == "reviewed" and prior.get("request_sha256") == key:
            return prior
    receipt = {
        "status": "retryable", "run_id": run_id, "baseline_run_id": payload["baseline"]["run_id"] if baseline else None,
        "classification": payload["classification"], "model_tag": request["model"], "prompt_version": prompt_version,
        "prompt_sha256": identity(messages), "request_sha256": key,
        "generation": request["options"], "endpoint": "http://127.0.0.1:11434/api/chat", "model_host": socket.gethostname(),
        "record_sha256": identity(record), "baseline_sha256": identity(baseline) if baseline is not None else None,
        "comparison": payload["comparison"], "review_input": payload, "receipt": str(output),
        "time_utc": utc(), "review": None, "error": None,
    }
    if record.get("diagnostic"):
        receipt["diagnostic_provenance"] = {key: value for key, value in record["diagnostic"].items()
                                            if key.endswith(("_sha256", "_path"))}
    try:
        response = chat(request, config["timeout_s"])
        message = response.get("message")
        raw = message.get("content") if isinstance(message, dict) else None
        if not isinstance(raw, str):
            raise ReviewError("Ollama message content is missing")
        receipt["raw_response"] = raw
        receipt["ollama"] = select_fields(response, ("done_reason", "total_duration", "load_duration",
                                                   "prompt_eval_count", "eval_count"))
        receipt["review"] = validate_response(raw, payload)
        receipt["status"] = "reviewed"
    except (OSError, HTTPException, ValueError) as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
    save(output, receipt)
    return receipt


def find_run(run_id):
    if not re.fullmatch(r"[0-9a-f]{20,64}", run_id):
        raise ReviewError("Use the evaluation ID or its 20-character archive prefix")
    location = EVALUATIONS / run_id[:20]
    path = location / "result.json"
    if not path.is_file():
        attempts = sorted(location.glob("*/evaluation.json"), reverse=True)
        if not attempts:
            from .a71_review_record import RUN_ID, load_record
            if RUN_ID.startswith(run_id):
                return load_record()
            raise ReviewError(f"No committed aircraft result for {run_id}")
        path = attempts[0]
    record = read(path)
    if not record.get("evaluation_id", "").startswith(run_id) or identity(record["inputs"]) != record["evaluation_id"]:
        raise ReviewError("Saved evaluation does not match its archive identity")
    return record


def baseline_for(record):
    # Only auto-link an unambiguous named baseline from the same family and mission.
    inputs = record["inputs"]
    if record.get("diagnostic") or inputs.get("experiment") == "baseline":
        return None
    matches = []
    for path in EVALUATIONS.glob("*/result.json"):
        baseline = read(path)
        other = baseline.get("inputs") or {}
        if (other.get("experiment") == "baseline" and baseline.get("family") == record.get("family")
                and other.get("mission") == inputs.get("mission") and other.get("solver") == inputs.get("solver")
                and baseline.get("evaluation_id") != record["evaluation_id"]):
            matches.append(baseline)
    return matches[0] if len(matches) == 1 else None


def review_run(run_id, baseline_run_id=None, model=None, refresh=False):
    record = find_run(run_id)
    baseline = find_run(baseline_run_id) if baseline_run_id else baseline_for(record)
    return review_record(record, baseline, model or read(CONFIG)["default_model"], refresh=refresh)
