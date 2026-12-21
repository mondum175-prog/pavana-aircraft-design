"""Read-only, source-bound A-71 kink-v2 mesh diagnostic for local advisory review.

This adapter reads existing evidence only. It neither runs a solver nor turns a
target-specific trim result into whole-aircraft feasibility or mission fuel.
"""

import hashlib
import json
import math
from pathlib import Path


RUN_ID = "9c20ce131366764e0787d220a0bafe728bb8e0d43a0a4f75454480a363d0d2e7"
WORKSPACE = Path(__file__).resolve().parents[3]
CASE = WORKSPACE / "work/focus_a/kink_lane/v2"
BENCHMARK = WORKSPACE / "outputs/Pristine_Skies_Benchmark/benchmark.v1.json"
BENCHMARK_SHA256 = "7a289e2a62f1f328b9ddbaaabe91e27f00d5b6a9335149cf78842f0ecf4504ae"
PINS = {
    "committed.json": "d1caa4762f0b749b09c083f667bc7aecc19baf945971be64dc4e351344937bcb",
    "result.json": "f386358ccdc1a685b24d0731e741c40da23738b328189e7d348b7f4da54a0eda",
    "identity.json": "6daccf67ef90aa820c6c44aedebdd41c11ac154ca9679b0ff81965ef747620f4",
    "preflight.json": "a383a3131b007154e5c261e5ca61209c57e87e95632d0b338422e963aa47dd3a",
}
TRIM_PINS = {
    ("0.2", "19x49"): "8e2269ed4f729667e3c2035a4ee04e045fbfc4e3f94cb5cf5057677a36f8cb3d",
    ("0.2", "25x65"): "9b919f7c836f29a59a3087ae951e483d4904af4f4781277b298259d9fc041dcb",
    ("0.35", "19x49"): "d5e43a6385993bcebaed39e72377573ebab421484d2a947af816b2b734ecd114",
    ("0.35", "25x65"): "ba90725509c48efec0481461884de584851310704ee6dc582b811a40074aaacc",
}
WAKE = {"wake_iterations": 128, "wake_relaxation": .25, "wake_nodes": 16,
        "nonlinear_convergence_factor": 1.0}


class EvidenceError(ValueError):
    """The existing diagnostic no longer matches its pinned evidence."""


def _require(condition, message):
    if not condition:
        raise EvidenceError(message)


def _inside_case(path):
    resolved = Path(path).resolve()
    _require(resolved.is_relative_to(CASE.resolve()), "Evidence pointer escapes the pinned A-71 case")
    return resolved


def _bytes(path, expected):
    data = Path(path).read_bytes()
    _require(hashlib.sha256(data).hexdigest() == expected, f"Evidence checksum changed: {path}")
    return data


def _json(path, expected):
    try:
        return json.loads(_bytes(path, expected))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceError(f"Required diagnostic evidence unavailable: {path}") from exc


def _number(value, name):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value),
             f"Nonfinite or missing diagnostic value: {name}")
    return value


def _point(target, mesh, summary, identity):
    lane = CASE / "wake-1" / f"{mesh}-cl{round(100 * float(target))}"
    trim_path = lane / f"{mesh}_trim.json"
    trim = _json(trim_path, TRIM_PINS[target, mesh])
    point = trim["point"]
    native_path = _inside_case(Path(point["folder"]) / "result.json")
    native_sha = summary["native_result_sha256"][0 if mesh == "19x49" else 1]
    raw = _json(native_path, native_sha)
    _require(raw == point and trim["native_result_sha256"] == native_sha,
             "Target-specific trim differs from its native result")
    _require(raw["outcome"] == "completed" and raw["exit_code"] == 0 and raw["history_accepted"] is True,
             "The native diagnostic is not a completed accepted-history solve")
    expected_mesh = [int(x) for x in mesh.split("x")]
    _require(raw["identity"]["mesh"] == expected_mesh, "Native mesh differs from the paired diagnostic")
    for field in ("model_sha256", "template_sha256", "adapter_sha256", "vspscript_sha256", "vspaero_sha256"):
        _require(raw["identity"][field] == identity["native_identity"][field],
                 f"Native candidate/tool identity differs: {field}")
    _require(raw["effective_solver_settings"] == WAKE and raw["solver_settings_match_requested"] is True,
             "Native wake settings differ from the committed diagnostic")
    receipt = trim["receipt"]
    _require(receipt["status"] == "rechecked_trim_pass" and receipt["numerical_trim_screen_pass"] is True
             and receipt["target_cl"] == float(target) and receipt["mesh"] == expected_mesh
             and receipt["effective_wake_settings"] == WAKE, "Target-specific trim receipt does not pass")
    checks = receipt["native_checks"]
    _require(checks["status"] == "history_screen_pass" and checks["pitch_residual_pass"] is True
             and checks["lift_residual_pass"] is True, "Target-specific trim/history checks do not pass")
    for member, digest in raw["files"].items():
        _bytes(_inside_case(native_path.parent / member), digest)
    for member, digest in ((receipt["history_member"], receipt["history_sha256"]),
                           (receipt["settings_member"], receipt["settings_sha256"])):
        _bytes(_inside_case(lane / member), digest)
    terminal = checks["terminal_coefficients"]
    for raw_name, history_name in (("cl", "CLtot"), ("cmy", "CMytot"), ("cdiw", "CDiw")):
        _require(_number(raw[raw_name], raw_name) == terminal[history_name],
                 "Trim receipt terminal coefficient differs from native output")
    row = summary["middle" if mesh == "19x49" else "fine"]
    _require(all(row[key] == raw[key] for key in ("cl", "cmy", "cdiw"))
             and row["cs"] == terminal["CStot"], "Committed pair differs from its native coefficients")
    return {"raw": raw, "receipt": receipt, "trim_path": trim_path, "trim_sha": TRIM_PINS[target, mesh],
            "native_path": native_path, "native_sha": native_sha}


def load_record():
    """Load an honest diagnostic-shaped record after checking its local evidence."""
    commit, summary, identity, preflight = (
        _json(CASE / name, PINS[name]) for name in ("committed.json", "result.json", "identity.json", "preflight.json"))
    for member in ("result", "identity", "preflight"):
        _require(commit[member + "_sha256"] == PINS[member + ".json"], "Commit pointer differs from its pinned file")
    _require(summary["candidate_sha256"] == identity["candidate_sha256"] == preflight["candidate_sha256"] == RUN_ID,
             "Evidence belongs to a different candidate")
    _require(identity["benchmark_sha256"] == BENCHMARK_SHA256, "Candidate benchmark differs")
    benchmark = _json(BENCHMARK, BENCHMARK_SHA256)
    limit = _number(benchmark["requirements"]["mesh_tolerances"]["fine_pair_induced_drag_fraction"], "drag gap limit")
    _require(limit == .01 and preflight["wake"] == WAKE, "Pinned diagnostic benchmark or wake changed")
    _bytes(CASE / "input.vsp3", identity["native_identity"]["model_sha256"])
    _bytes(CASE / "template/reproduce.vspscript", identity["native_identity"]["template_sha256"])
    _require(summary["station_deltas_deg"] == identity["station_deltas_deg"], "Candidate twist declarations differ")
    _require(summary["overall_aircraft_verified"] is False and summary["all_three_drag_and_loads_pass"] is False,
             "The pinned record unexpectedly asserts whole-aircraft success")
    points = {}
    for target in ("0.2", "0.35"):
        pair = summary["pairs"][target]
        for mesh in ("19x49", "25x65"):
            points[target, mesh] = _point(target, mesh, pair, identity)
        difference = pair["middle"]["cdiw"] - pair["fine"]["cdiw"]
        gap = abs(difference) / abs(pair["fine"]["cdiw"])
        _require(gap == pair["relative_induced_drag_change"] == summary["raw_drag_gaps"][target]
                 and difference == pair["signed_induced_drag_difference"], "Committed drag-gap arithmetic differs")
        loads = pair["signed_loads"]
        _json(_inside_case(loads["path"]), loads["sha256"])
        _require(loads["status"] == summary["load_status"][target] == "pass", "Signed-load comparison did not pass")
    _require("0.55" not in summary["pairs"] and "0.55" not in summary["raw_drag_gaps"],
             "The committed summary changed its high-lift coverage")
    selected = points["0.2", "25x65"]
    raw, receipt = selected["raw"], selected["receipt"]
    condition = receipt["condition"]
    _require(condition["Mach"] == .78 and condition["Sref"] == 207.9,
             "Selected diagnostic flight/reference conditions changed")
    generic = raw["numerical_screen"]
    # No altitude is encoded in this sweep/trim receipt. The separate parasite
    # routine's 10668 m setting and mission defaults must not fill that gap.
    flight = {"mach": condition["Mach"], "altitude_m": None,
              "density_kg_m3": condition["Rho"], "speed_m_s": condition["Vinf"]}
    facts = {
        "scope": "Reduced-lifting-surface matched-mesh diagnostic; no mission or whole-aircraft acceptance",
        "strict_gap_limit_fraction": limit,
        "low_target_cl": .2, "low_gap_fraction": summary["raw_drag_gaps"]["0.2"],
        "low_gap_percent": 100 * summary["raw_drag_gaps"]["0.2"],
        "low_strict_gap_pass": summary["raw_drag_gaps"]["0.2"] < limit,
        "low_medium_cdiw": summary["pairs"]["0.2"]["middle"]["cdiw"],
        "low_fine_cdiw": summary["pairs"]["0.2"]["fine"]["cdiw"],
        "low_signed_loads_pass": True,
        "middle_target_cl": .35, "middle_gap_fraction": summary["raw_drag_gaps"]["0.35"],
        "middle_gap_percent": 100 * summary["raw_drag_gaps"]["0.35"],
        "middle_strict_gap_pass": summary["raw_drag_gaps"]["0.35"] < limit,
        "middle_medium_cdiw": summary["pairs"]["0.35"]["middle"]["cdiw"],
        "middle_fine_cdiw": summary["pairs"]["0.35"]["fine"]["cdiw"],
        "middle_signed_loads_pass": True,
        "high_target_cl": .55, "high_status": "Missing from this committed matched-pair summary; unevaluated here",
        "high_gap_fraction": None, "high_strict_gap_pass": None,
        "selected_mesh": "25x65", "selected_target_cl": .2,
        "selected_target_specific_trim_pass": receipt["numerical_trim_screen_pass"],
        "selected_history_accepted": raw["history_accepted"],
        "selected_raw_generic_screen_status": generic["status"],
        "selected_raw_generic_screen_accepted": generic["accepted"],
        "selected_raw_generic_lift_residual_pass": generic["checks"]["lift_residual"],
        "selected_raw_overall_supported_pass": raw["overall_supported_pass"],
        "altitude_status": "Not encoded in the committed lifting-surface sweep/target receipt; not inferred from mission defaults",
        "selected_beta_deg": condition["Beta"], "selected_reynolds_cref": condition["ReCref"],
        "selected_side_coefficient": receipt["native_checks"]["terminal_coefficients"]["CStot"],
        "wake_iterations": WAKE["wake_iterations"], "wake_relaxation": WAKE["wake_relaxation"],
        "wake_nodes": WAKE["wake_nodes"], "nonlinear_convergence_factor": WAKE["nonlinear_convergence_factor"],
        "committed_result_path": str(CASE / "result.json"), "committed_result_sha256": PINS["result.json"],
        "commit_sha256": PINS["committed.json"], "identity_sha256": PINS["identity.json"],
        "preflight_sha256": PINS["preflight.json"], "benchmark_sha256": BENCHMARK_SHA256,
        "selected_native_result_path": str(selected["native_path"]), "selected_native_result_sha256": selected["native_sha"],
        "selected_trim_receipt_path": str(selected["trim_path"]), "selected_trim_receipt_sha256": selected["trim_sha"],
        "selected_history_sha256": receipt["history_sha256"], "selected_settings_sha256": receipt["settings_sha256"],
        "native_adapter_sha256": raw["identity"]["adapter_sha256"],
        "selected_executed_script_sha256": raw["identity"]["executed_script_sha256"],
    }
    _require(all(value is None or isinstance(value, (str, int, float, bool)) for value in facts.values()),
             "Advisory diagnostic facts must be flat scalars")
    return {
        "evaluation_id": RUN_ID, "family": "A71", "design_id": "A71-kink-v2",
        "status": "Diagnostic completed", "verified_feasible": False, "training_eligible": False,
        "inputs": {"experiment": "committed_kink_v2_matched_mesh_diagnostic",
                   "parameters": {**identity["station_deltas_deg"],
                                  "wing_thickness_scale": identity["parameters"]["wing_thickness_scale"]},
                   "solver_settings": WAKE.copy(),
                   "solver": {"vspaero.exe": raw["identity"]["vspaero_sha256"],
                              "vspscript.exe": raw["identity"]["vspscript_sha256"]}},
        "geometry": {"geometry_revision": "A71-kink-v2:" + RUN_ID,
                     "model_sha256": identity["native_identity"]["model_sha256"],
                     "template_sha256": identity["native_identity"]["template_sha256"],
                     "reference": {"Sref_m2": condition["Sref"]},
                     "scope": raw["identity"]["omissions"]},
        "aero": {"status": "Diagnostic", "method": "VSPAERO reduced-lifting-surface free-wake diagnostic",
                 "points": [{"status": "completed", "cl": raw["cl"], "cmy": raw["cmy"], "cdiw": raw["cdiw"],
                             "history_accepted": raw["history_accepted"], "mesh": raw["identity"]["mesh"],
                             "alpha_deg": raw["alpha_deg"], "incidence_deg": raw["incidence_deg"],
                             "pitch_residual": receipt["native_checks"]["trim_residuals"]["pitch"],
                             "lift_residual": receipt["native_checks"]["trim_residuals"]["lift"],
                             "cg_x_m": condition["X_cg"], "flight": flight}]},
        "unresolved": [
            "CL0.20 matched-mesh induced-drag gap exceeds the unchanged strict 1% limit.",
            "The committed summary has no matched CL0.55 pair; no all-three convergence claim.",
            "Independent wake and derivative acceptance are not established by this committed summary.",
            "Altitude is not explicit in the selected sweep/target receipt.",
            "Raw generic screen flags differ from target-specific trim flags and are retained separately.",
            "Reduced lifting surfaces omit complete body and thrust moments and use nominal fixed CG.",
            "No verified total drag, mission fuel, propulsion, installation, structural/fatigue or whole-aircraft acceptance is supplied.",
        ],
        "diagnostic": facts,
    }
