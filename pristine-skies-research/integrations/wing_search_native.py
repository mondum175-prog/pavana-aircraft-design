"""Run and replay isolated A-71 spanwise camber candidates at matched lift."""

from dataclasses import replace
from functools import lru_cache
import math
from numbers import Real
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ps.core import ROOT, VSP, digest, identity, legacy, read, save
from . import vspaero_airfoil_optimize_native as direct
from . import vspaero_airfoil_study as study
from . import vspaero_wing_tandem_bridge as bridge


BENCHMARK = ROOT.parent / "Pristine_Skies_Benchmark/benchmark.v1.json"
FINE_MESHES = ((19, 49), (25, 65))
ALLOWED_MESHES = (study.GRID, *FINE_MESHES)
OFFSET_NAMES = tuple(f"{station}_{basis}" for station in bridge.SPANWISE_STATIONS
                     for basis in bridge.SPANWISE_BASIS)
OFFSET_BOUNDS = (.0015, .0015, .0075, .01125, .0015, .0015)


@lru_cache(maxsize=32)
def _executable_hash(path, mtime_ns, size):
    return digest(path)


def executable_hash(path):
    stat = path.stat()
    return _executable_hash(path, stat.st_mtime_ns, stat.st_size)


def native_contract(mesh=study.GRID, wake_nodes=study.WAKE_NODES):
    """Describe this exact solver configuration without running a solver."""
    mesh = tuple(mesh)
    if (any(type(value) is not int for value in mesh) or mesh not in ALLOWED_MESHES
            or type(wake_nodes) is not int or wake_nodes not in (8, 16, 32)):
        raise ValueError("Use a declared VSPAERO mesh and 8, 16, or 32 wake nodes")
    reference = study.references()
    if not math.isclose(reference["MachStart"], .78, rel_tol=0, abs_tol=1e-12):
        raise ValueError("The candidate protocol requires the archived Mach 0.78 reference")
    info = {
        "schema": "pavana-wing-search-native-v1",
        "solver_version": bridge.NATIVE_VERSION,
        "solver_threads": 1,
        "geometry": "A-71 isolated complete semispans, thin camber surface",
        "model_sha256": digest(study.MODEL),
        "reference_deck_sha256": digest(study.REFERENCE),
        "benchmark_sha256": digest(BENCHMARK),
        "vspscript_sha256": executable_hash(VSP / "vspscript.exe"),
        "vspaero_sha256": executable_hash(VSP / "vspaero.exe"),
        "solver_driver_sha256": {Path(path).name: digest(path) for path in (
            __file__, study.__file__, bridge.__file__, direct.__file__,
            ROOT.parent / "Pristine_Skies_Optimization/runner.py",
        )},
        "reference": reference,
        "mesh": list(mesh),
        "wake": {"nodes": wake_nodes, "iterations": study.THIN.wake_iterations,
                 "relaxation": study.THIN.wake_relaxation},
        "bracket_alpha_deg": list(study.ANGLES),
        "target_cl": list(direct.TARGETS),
        "lift_tolerance": direct.LIFT_TOLERANCE,
        "offset_names": list(OFFSET_NAMES),
        "offset_max_abs_over_chord": list(OFFSET_BOUNDS),
        "coefficients": bridge.COEFFICIENTS,
        "coefficient_units": "dimensionless",
        "angle_units": "degrees",
        "mesh_drag_gap_limit": read(BENCHMARK)["requirements"]["mesh_tolerances"]["fine_pair_induced_drag_fraction"],
    }
    return {"id": identity(info), **info}


def checked_offsets(values):
    values = tuple(values)
    if len(values) != len(OFFSET_NAMES) or any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value)
        or abs(value) > bound for value, bound in zip(values, OFFSET_BOUNDS, strict=True)
    ):
        raise ValueError(f"Expected six finite signed fore/aft offsets inside ±{OFFSET_BOUNDS} chord")
    return tuple(round(float(value), 12) or 0. for value in values)


def expected_files(offsets):
    return set(direct.REPLAY_ARTIFACTS) | {
        f"section-{station}.dat" for station, offset in enumerate(offsets)
        if station != study.STATION and offset != (0., 0.)
    }


def verify_attempt(folder, receipt, proposal, offsets, angles, contract):
    """Bind cached coefficients to the same actual CAM/Tessellation, deck and native solver history."""
    if Path(receipt["path"]).resolve() != folder or receipt["status"] not in ("accepted", "failed"):
        raise ValueError(f"Unexpected native receipt at {folder}")
    files = receipt["files"]
    expected = expected_files(offsets)
    if not set(files).issubset(expected) or any(digest(folder / name) != sha for name, sha in files.items()):
        raise ValueError(f"VSPAERO native evidence checksum changed at {folder}")
    if receipt["status"] == "failed":
        return receipt
    if set(files) != expected or receipt["exit_code"] != 0:
        raise ValueError(f"Accepted VSPAERO result lacks complete files at {folder}")
    console = (folder / "console.log").read_text(errors="replace")
    if (contract["solver_version"] not in console or "Initializing OPENMP for 1 threads" not in console
            or any(error in console for error in ("ERR:", "API_ERROR:"))):
        raise ValueError(f"VSPAERO log fails accepted execution checks at {folder}")
    fingerprint, readback = bridge.verified_spanwise_model(folder, proposal)
    wing, _ = study.wing_node(folder / "wing.vsp3")
    for field, value in zip(("SectTess_U", "Tess_W"), contract["mesh"], strict=True):
        if {float(node.get("Value")) for node in wing.iter(field)} != {float(value)}:
            raise ValueError(f"OpenVSP did not install the declared {field} tessellation at {folder}")
    inputs = direct.verify_inputs(folder / "point.vspaero", contract["reference"], angles, study.THIN,
                                 wake_nodes=contract["wake"]["nodes"])
    rows = study.labels(folder, contract["reference"], angles=inputs)
    for row, polar in zip(rows, study.polar_rows(folder / "point.polar"), strict=True):
        row["actual_alpha_deg"] = polar["AoA"]
    if (not all(row["accepted"] for row in rows) or rows != receipt["rows"]
            or fingerprint != receipt["section_fingerprint"] or readback != receipt["geometry_readback"]):
        raise ValueError(f"Native replay differs from accepted VSPAERO receipt at {folder}")
    return receipt


def save_geometry(folder, attempt, previous):
    path = Path(attempt["path"]) / "wing.vsp3"
    sample = folder / "wing_geometry.npz"
    if previous is None:
        xyz, = bridge.sample_native([path])
        with TemporaryDirectory(prefix="wing-geometry-", dir=folder) as stage:
            pending = Path(stage) / sample.name
            np.savez_compressed(pending, geometry=xyz)
            os.replace(pending, sample)
    return {
        "geometry_id": attempt["section_fingerprint"],
        "model_path": str(path),
        "model_sha256": attempt["files"]["wing.vsp3"],
        "samples_path": str(sample),
        "samples_sha256": digest(sample),
        "samples_axes_units": "OpenVSP global X aft, Y starboard, Z up, metres",
        "samples_indexing": "9 root-to-tip stations × 2 surfaces × 33 LE-to-TE points × XYZ",
        "readback": attempt["geometry_readback"],
    }


def evaluate_candidate(run_root, offsets, *, expected_contract_id=None, mesh=study.GRID,
                       wake_nodes=study.WAKE_NODES):
    """Evaluate one design or replay its durable native receipts with no additional solver calls."""
    legacy()
    flat = checked_offsets(offsets)
    offsets = tuple(zip(flat[::2], flat[1::2], strict=True))
    contract = native_contract(mesh, wake_nodes)
    if expected_contract_id is not None and contract["id"] != expected_contract_id:
        raise ValueError("Current native candidate protocol differs from the search contract")
    design_id = identity({"parent": contract["model_sha256"], "offsets": flat})
    candidate_id = identity({"design": design_id, "native_contract": contract["id"]})
    folder = Path(run_root).resolve() / candidate_id[:24]
    result_path = folder / "result.json"
    folder.mkdir(parents=True, exist_ok=True)
    with study.lock(replace(study.THIN, directory=folder)):
        previous = read(result_path) if result_path.exists() else None
        if previous is not None and previous.get("candidate_id") != candidate_id:
            raise ValueError(f"Cached result identity changed at {result_path}")
        wing, _ = study.wing_node(study.MODEL)
        base = np.stack([study.section(curve, study.X) for curve in study.curves(wing)])
        proposal = bridge.spanwise_proposal(base, offsets)
        case_count = 0

        def solve(angles):
            nonlocal case_count
            key = identity({"alpha_deg": list(angles)})[:16]
            case = folder / f"alpha-{key}"
            case.mkdir(exist_ok=True)
            for attempt in sorted(case.glob("attempt-*/result.json"), reverse=True):
                return verify_attempt(attempt.parent, read(attempt), proposal, offsets, angles, contract)
            if previous is not None:
                raise ValueError(f"Completed candidate is missing the archived native result for {angles}")
            used = [int(path.name.split("-")[-1]) for path in case.glob("attempt-*") if path.is_dir()]
            attempt = case / f"attempt-{max(used, default=0) + 1:03d}"
            case_count += 1
            result = bridge.solve_spanwise(
                attempt, offsets, base, angles, contract["reference"],
                mesh=tuple(contract["mesh"]), wake_nodes=wake_nodes,
                timeout_s=180 if tuple(contract["mesh"]) == study.GRID else 1200,
            )
            return verify_attempt(attempt, result, proposal, offsets, angles, contract)

        sweep = solve(study.ANGLES)
        accepted = sweep["status"] == "accepted"
        geometry = save_geometry(folder, sweep, previous) if accepted else None
        points = [direct.matched_point(target, sweep["rows"], solve) for target in direct.TARGETS if accepted]
        for point in points:
            point["numerical_pass"] = point["status"] == "matched"
            if point["numerical_pass"]:
                attempt = point["attempts"][-1]
                if attempt["section_fingerprint"] != geometry["geometry_id"]:
                    raise ValueError("A matched-lift result belongs to a different installed wing geometry")
                point["geometry_id"] = geometry["geometry_id"]
                point["native_receipt_sha256"] = digest(Path(attempt["path"]) / "result.json")
        result = {
            "schema": contract["schema"],
            "candidate_id": candidate_id,
            "design_id": design_id,
            "offsets": list(flat),
            "offset_units": "fraction of local chord",
            "status": "matched" if len(points) == len(direct.TARGETS)
                      and all(point["numerical_pass"] for point in points) else "not_matched",
            "native_contract": contract,
            "geometry": geometry,
            "sweep": sweep,
            "sweep_receipt_sha256": digest(Path(sweep["path"]) / "result.json"),
            "matched_points": points,
            "drag_quantity": "VSPAERO CDiw induced drag on the isolated wing",
            "benchmark_compatibility": {
                "benchmark_sha256": contract["benchmark_sha256"],
                "same_contract_required_for_rank": True,
                "full_aircraft_benchmark_verified": False,
                "evidence_scope": "isolated-wing fixed-lift induced drag and pitching moment",
            },
            "native_invocations": case_count if previous is None else previous["native_invocations"],
            "result_path": str(result_path),
        }
        if previous is not None and previous != result:
            raise ValueError(f"Candidate receipt disagrees with independent native replay at {result_path}")
        if previous is None:
            save(result_path, result)
        return result


def evaluate_confirmation(run_root, offsets, *, wake_nodes=study.WAKE_NODES):
    """Check the isolated wing at the 19×49 and 25×65 meshes under one wake setting."""
    middle, fine = (
        evaluate_candidate(run_root, offsets, mesh=mesh, wake_nodes=wake_nodes)
        for mesh in FINE_MESHES
    )
    gate = fine["native_contract"]["mesh_drag_gap_limit"]
    gaps = []
    if middle["status"] == fine["status"] == "matched":
        if middle["geometry"]["geometry_id"] != fine["geometry"]["geometry_id"]:
            raise ValueError("Fine grids do not belong to the same installed wing")
        for a, b in zip(middle["matched_points"], fine["matched_points"], strict=True):
            gap = abs(a["cdiw"] - b["cdiw"]) / b["cdiw"]
            gaps.append({"target_cl": b["target_cl"], "mesh_19x49_cdiw": a["cdiw"],
                         "mesh_25x65_cdiw": b["cdiw"], "relative_gap": gap, "within_limit": gap < gate})
    result = {
        "design_id": fine["design_id"], "wake_nodes": wake_nodes,
        "source_result_paths": [middle["result_path"], fine["result_path"]],
        "source_result_hashes": [digest(middle["result_path"]), digest(fine["result_path"])],
        "relative_gap_limit": gate, "target_gaps": gaps,
        "mesh_check_pass": len(gaps) == len(direct.TARGETS) and all(point["within_limit"] for point in gaps),
        "full_aircraft_benchmark_verified": False,
    }
    save(Path(run_root) / f"fine-pair-{identity(result)[:24]}.json", result)
    return result
