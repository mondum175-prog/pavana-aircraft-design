"""Run one isolated full-CAD native A-71 verification case."""

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[3]
BENCHMARK = ROOT / "outputs/Pristine_Skies_Benchmark/benchmark.v1.json"
BENCHMARK_SHA256 = "7a289e2a62f1f328b9ddbaaabe91e27f00d5b6a9335149cf78842f0ecf4504ae"
REVISION = "revision_v2_low"
MODEL_SHA256 = "ec09f7af47292e5374d445f598363a60597eb5186a16f062166b816ab304ebc7"
REPORT = ROOT / f"work/focus_a/m71/engine_installation/{REVISION}/report.json"
MODEL_RECEIPT = ROOT / "work/focus_a/fuel_a71/t125/fuel.json"
CASES = (
    "destination_cruise", "reserve_cruise", "hold",
    "climb_5000", "climb_15000", "climb_25000",
    "descent_5000", "descent_15000", "descent_25000",
)
MESHES = {"13x33": (13, 33), "19x49": (19, 49), "25x65": (25, 65)}
WAKE_PROFILES = {
    "standard": {},
    "dense": {"wake_nodes": 32},
    "damped": {"wake_iterations": 255, "wake_relaxation": 0.10, "nonlinear_convergence_factor": 0.10},
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def work_path(path):
    path = path.resolve()
    if path == ROOT / "work" or not path.is_relative_to(ROOT / "work"):
        raise ValueError("Use a dedicated verification directory under the project work folder")
    for reserved in (
        "airfoil_tandem", "focus_a", "pavana24", "run_verification",
        "run_verification_native", "research_full_verification",
    ):
        if path.is_relative_to(ROOT / "work" / reserved):
            raise ValueError("The verification directory must be separate from existing solver state")
    return path


@dataclass(frozen=True)
class Inputs:
    model: Path
    inputs: dict
    mesh_contract: dict


def identity(revision):
    policy_hash = digest(BENCHMARK)
    if policy_hash != BENCHMARK_SHA256 or revision != REVISION:
        raise ValueError("The pinned benchmark or supported A-71 revision differs")
    policy = read(BENCHMARK)
    for relative, checksum in policy["source_sha256"].items():
        if digest(ROOT / relative) != checksum:
            raise ValueError(f"The frozen benchmark source differs: {relative}")
    report = read(REPORT)
    cad = report["revision_cad"]
    model = Path(cad["path"]).resolve()
    receipt = read(MODEL_RECEIPT)
    if (
        not model.is_relative_to(REPORT.parent)
        or cad["sha256"] != MODEL_SHA256
        or digest(model) != MODEL_SHA256
        or cad["native_reopen_verified"] is not True
        or report["benchmark_sha256"] != policy_hash
        or report["parent_candidate_sha256"] != receipt["candidate_sha256"]
        or report["source_aircraft_and_all_non_nacelle_geometry_preserved"] is not True
    ):
        raise ValueError("The full-aircraft CAD differs from its pinned A-71 geometry receipt")
    inputs = {
        "benchmark_sha256": policy_hash,
        "revision": revision,
        "cad_file": str(model),
        "cad_sha256": MODEL_SHA256,
        "cad_receipt_sha256": digest(REPORT),
        "source_a71_sha256": receipt["candidate_sha256"],
        "source_a71_receipt_sha256": digest(MODEL_RECEIPT),
    }
    return Inputs(model, inputs, policy["requirements"]["mesh_tolerances"])


def configure(directory, stopped):
    # The checked legacy driver is loaded in this dedicated process. Its output
    # and stop hooks point at this attempt, leaving all existing lanes alone.
    sys.path.insert(0, str(ROOT / "work/focus_a/kink_lane"))
    import fuel_engineering
    import mission_aero
    from mission_reserve_trim import ReserveCandidate

    mission_aero.AERO = directory / "aero"
    fuel_engineering.ROOT = directory / "fuel_basis"
    fuel_engineering.queue.paused = stopped
    source, _, coarse_controls = mission_aero.fixed("A71")
    source.cfg = {**source.cfg, "_cancel_check": stopped}
    airframe = mission_aero.repair.definitions(source.cfg, "A")
    _, template, _, _ = mission_aero.study.k.native._template(source.cfg, "A")
    text = template.read_text(encoding="utf-8")
    pattern = r'"cref",array<double>=\{\s*([^}]+)'
    match = re.search(pattern, text)
    if match is None:
        raise ValueError("The pinned native template does not declare a reference chord")
    chord = float(match[1])
    nodes = mission_aero.plan(airframe["Sref_m2"], chord)
    return mission_aero, ReserveCandidate, source, coarse_controls, nodes


def prepare_handoff(inputs, directory, screen):
    from ps.core import save
    from . import a71_cad_handoff as handoff

    directory = work_path(directory)
    path = directory / "handoff.json"
    pins = {"benchmark_sha256": inputs.inputs["benchmark_sha256"],
            "parent_aircraft_cad_sha256": inputs.inputs["cad_sha256"],
            "handoff_code_sha256": digest(Path(handoff.__file__))}
    with handoff.study.lock(replace(handoff.study.THIN, directory=directory)):
        if path.is_file():
            receipt = read(path)
            cad = directory / "aircraft.vsp3"
            expected_files = {"aircraft.vsp3", "reopened.vsp3", "installed_section.dat", "build.vspscript",
                              "build.log", "reopen.vspscript", "reopen.log"}
            if (any(receipt[key] != value for key, value in pins.items())
                    or receipt["schema"] != handoff.SCHEMA or receipt["screen"] != screen.evidence
                    or receipt["derived_cad"] != str(cad) or set(receipt["files"]) != expected_files
                    or receipt["derived_cad_sha256"] != receipt["files"][cad.name]
                    or receipt["parent_aircraft_claims_transferred"] is not False
                    or any(digest(directory / name) != hash_value for name, hash_value in receipt["files"].items())):
                raise ValueError("Existing CAD handoff differs from the checked inputs or files")
        else:
            cad, receipt = handoff.build(inputs.model, directory, screen)
            if receipt["parent_aircraft_cad_sha256"] != pins["parent_aircraft_cad_sha256"]:
                raise ValueError("Parent CAD changed during the native handoff")
            receipt.update(pins)
            save(path, receipt)
    intake_binding = {}
    if "aircraft_intake_receipt_sha256" in screen.evidence:
        intake_binding = {key: screen.evidence[key] for key in
                          ("source_section_sha256", "aircraft_intake_receipt_sha256")}
    return Inputs(cad, {
        **intake_binding,
        "benchmark_sha256": inputs.inputs["benchmark_sha256"], "revision": inputs.inputs["revision"],
        "cad_file": str(cad), "cad_sha256": receipt["derived_cad_sha256"],
        "cad_receipt_sha256": digest(path), "cad_receipt_path": str(path),
        "parent_aircraft_cad_sha256": pins["parent_aircraft_cad_sha256"],
        "wing_candidate": screen.evidence["candidate_id"], "parent_aircraft_claims_transferred": False,
    }, inputs.mesh_contract)


def run(args):
    directory = work_path(args.state_dir)
    stop_file = work_path(args.stop_file) if args.stop_file else directory / "STOP"
    inputs = identity(args.revision)
    mesh = MESHES[args.mesh]
    if list(mesh) not in inputs.mesh_contract["meshes"]:
        raise ValueError("The requested mesh is outside the pinned benchmark mesh matrix")
    if (
        args.case == "destination_cruise"
        and args.target_cl is not None
        and args.target_cl not in inputs.mesh_contract["target_cl"]
    ):
        raise ValueError("Use a pinned benchmark lift target for the destination-cruise matrix")
    details = {**inputs.inputs, "case": args.case, "mesh": list(mesh), "target_cl": args.target_cl}
    screen = None
    if args.wing_candidate:
        from .a71_cad_handoff import accept_campaign_intake, accept_screen
        if args.aircraft_intake:
            screen = accept_campaign_intake(args.wing_candidate, read(work_path(args.aircraft_intake)))
        else:
            screen = accept_screen(args.wing_candidate, rehearsal=args.allow_screen_test)
        details["wing_candidate"] = screen.evidence["candidate_id"]
        details["isolated_wing_evidence"] = screen.evidence
    if args.preflight:
        return {**details, "state": "inputs_checked"}

    def stopped():
        return stop_file.is_file() or (directory / "STOP").is_file()

    if stopped():
        return {**details, "state": "paused"}
    if screen is not None:
        inputs = prepare_handoff(inputs, args.handoff_dir or directory / "handoff", screen)
        details = {**inputs.inputs, "case": args.case, "mesh": list(mesh), "target_cl": args.target_cl}
        if args.handoff_only:
            return {"state": "cad_handoff_checked", "result_path": inputs.inputs["cad_receipt_path"],
                    "inputs": {**details, "rehearsal_only": screen.evidence["rehearsal_only"]}}
        if stopped():
            return {**details, "state": "paused"}
    directory.mkdir(parents=True, exist_ok=True)
    aero, candidate_type, source, coarse, nodes = configure(directory, stopped)
    case = nodes[args.case]
    target = args.target_cl
    if target is None:
        target = 0.35 if args.case == "destination_cruise" else case["initial_target_cl"]
    if args.case == "destination_cruise" and (
        case["mach"] != inputs.mesh_contract["mach"] or case["altitude_ft"] != inputs.mesh_contract["altitude_ft"]
    ):
        raise ValueError("Destination cruise operating conditions differ from the benchmark mesh matrix")
    controls = aero.seed(target, {cl: {"alpha_deg": a, "incidence_deg": i} for cl, (a, i) in coarse.items()})
    wake = {**aero.WAKE, **WAKE_PROFILES[args.wake_profile]}
    details = {**details, "target_cl": target, "flight_condition": case, "wake": wake}
    if args.wake_profile != "standard":
        details["wake_profile"] = args.wake_profile
    result = directory / "result.json"
    with aero.study.s.process_lock(directory / "case.lock"):
        if result.is_file():
            prior = read(result)
            if prior["inputs"] != details:
                raise ValueError("Existing outcome belongs to different native inputs")
            return prior
        aero.study.put(directory / "intent.json", details)
        aero.study.save(directory / "status.json", {"state": "starting", "inputs": details})
        candidate = candidate_type(source, args.case, case, baked_model=inputs.model, wake_preconditioner=True)
        candidate.progress_directory = directory
        lane = candidate.directory / f"{args.mesh}-cl{round(target * 1000)}"
        lane.mkdir(parents=True, exist_ok=True)
        accepted = candidate.baseline(lane, mesh, target, [(controls, wake)])
        status_path = lane / "status.json"
        result_data = {
            "state": "trim_checked" if accepted else "trim_unresolved",
            "inputs": details,
            "native_candidate": candidate.context,
            "independent_trim_receipt": accepted,
            "last_native_status": read(status_path) if status_path.is_file() else None,
            "full_aircraft_benchmark_complete": False,
            "scope": "One full-CAD aerodynamic point. Loading-dependent trim, propulsion and the other benchmark gates remain independently evaluated.",
        }
        aero.study.save(result, result_data)
        aero.study.save(directory / "status.json", {"state": result_data["state"], "result": str(result)})
        return result_data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--revision", choices=(REVISION,), default=REVISION)
    parser.add_argument("--case", choices=CASES, default="destination_cruise")
    parser.add_argument("--target-cl", type=float, choices=(0.20, 0.35, 0.55))
    parser.add_argument("--mesh", choices=MESHES, default="13x33")
    parser.add_argument("--wake-profile", choices=WAKE_PROFILES, default="standard")
    parser.add_argument("--wing-candidate", help="Receipt-proven A-71 airfoil candidate ID")
    parser.add_argument("--aircraft-intake", type=Path, help="Candidate-bound aircraft intake snapshot")
    parser.add_argument("--handoff-dir", type=Path, help="Optional directory for reusing the checked derived CAD")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--handoff-only", action="store_true", help="Build and reopen CAD without aerodynamic solves")
    parser.add_argument("--allow-screen-test", action="store_true", help="Permit an ineligible CAD rehearsal only")
    args = parser.parse_args(argv)
    if (args.handoff_only or args.handoff_dir or args.aircraft_intake) and not args.wing_candidate:
        parser.error("CAD handoff options require --wing-candidate")
    if args.allow_screen_test and (not args.handoff_only or args.aircraft_intake):
        parser.error("--allow-screen-test requires a legacy --handoff-only run")
    if os.name == "nt" and not (args.preflight or args.handoff_only):
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        if not kernel.SetPriorityClass(ctypes.c_void_p(-1), 0x00004000):
            raise ctypes.WinError(ctypes.get_last_error())
    result = run(args)
    print(json.dumps({
        "state": result["state"], "result": result.get("result_path", str(args.state_dir.resolve() / "result.json")),
        "inputs": result.get("inputs", result),
    }, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
