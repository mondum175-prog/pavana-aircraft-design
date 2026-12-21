"""Freeze and check the observed A-71 matched-lift wing-search references."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[3]
SURVEYS = WORKSPACE / "work/airfoil_tandem/wing_tandem_bridge"
CONTINUOUS = WORKSPACE / "work/airfoil_tandem/continuous"
AIRCRAFT_BENCHMARK = WORKSPACE / "outputs/Pristine_Skies_Benchmark/benchmark.v1.json"
LITERATURE_REGISTRY = Path(__file__).with_name("wing_3d_sources.json")
CL_POINTS = (.30, .35, .40)
LIFT_TOLERANCE = 2e-5
OFFSET_NAMES = ("root_fore", "root_aft", "kink_fore", "kink_aft", "tip_fore", "tip_aft")
SCREEN_LABEL = "A-71 isolated thin-wing native induced-drag screening"
MATCHED_ARCHIVES = (
    SURVEYS / "a71_matched_lift.npz",
    SURVEYS / "fresh_spanwise_01/a71_fresh_spanwise.npz",
)
FIXED_ANGLE_ARCHIVES = (
    SURVEYS / "a71_fixed_alpha.npz",
    SURVEYS / "fixed_alpha_spanwise_01/a71_spanwise_train_fixed_alpha.npz",
    SURVEYS / "fixed_alpha_spanwise_01/a71_spanwise_heldout_fixed_alpha.npz",
)
NATIVE_FIELDS = (
    "reference", "mesh", "wake", "target_cl", "lift_tolerance", "solver_version",
    "model_sha256", "reference_deck_sha256", "vspscript_sha256", "vspaero_sha256",
    "benchmark_sha256",
)
RAW_CASE_FILES = {"wing.vsp3", "acquire.vspscript", "console.log", "point.history",
                  "point.polar", "point.vspgeom", "point.vspaero", "point.vkey"}
COEFFICIENTS = ("cl", "cdiw", "cmy")
POINT_CONDITIONS = ("mach", "alpha_deg", "reynolds")


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def checked_document(path):
    source = Path(path).read_bytes()
    return json.loads(source.decode("utf-8-sig")), hashlib.sha256(source).hexdigest()


def number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} requires a finite number")
    return float(value)


def offset_vector(values):
    if not isinstance(values, (list, tuple)) or len(values) not in (2, 6):
        raise ValueError("Offsets must be kink fore/aft or the six ordered spanwise offsets")
    values = [number(value, "camber offset") for value in values]
    return [0., 0., *values, 0., 0.] if len(values) == 2 else values


def verified_case(folder, expected_hashes=None, expected_receipt_hash=None):
    """Recheck evidence on disk, including its archived point histories."""
    folder = Path(folder)
    receipt, sha = checked_document(folder / "result.json")
    if expected_receipt_hash is not None and expected_receipt_hash != sha:
        raise ValueError(f"Changed native receipt at {folder}")
    hashes = receipt.get("files") if expected_hashes is None else expected_hashes
    if (receipt.get("status") != "accepted" or not isinstance(hashes, dict)
            or not RAW_CASE_FILES.issubset(hashes)):
        raise ValueError(f"Incomplete or rejected native evidence at {folder}")
    installed_hashes = receipt.get("files", {})
    if installed_hashes and any(hashes.get(name) != value for name, value in installed_hashes.items()):
        raise ValueError(f"Native evidence digests disagree at {folder}")
    for name, value in hashes.items():
        if not isinstance(name, str) or Path(name).name != name or digest(folder / name) != value:
            raise ValueError(f"Changed native evidence {folder / name}")
    console = (folder / "console.log").read_text(encoding="utf-8", errors="replace")
    solver = re.search(r"(?m)^[ \t]*VERSION (OpenVSP \S+)", console)
    threads = re.search(r"NumberOfThreads_:\s+(\d+)", console)
    if not solver or not threads or "ERR:" in console or "API_ERROR:" in console:
        raise ValueError(f"Missing clean solver/version/thread trace in {folder}")
    return receipt, sha, solver.group(1), int(threads.group(1))


def validated_row(receipt, inputs, outputs):
    matches = [
        row for row in receipt.get("rows", [])
        if isinstance(row.get("conditions"), list) and len(row["conditions"]) == len(inputs)
        and np.allclose(row["conditions"], inputs, atol=1e-10, rtol=0)
    ]
    if len(matches) != 1:
        raise ValueError("Receipt does not identify exactly one requested condition")
    row = matches[0]
    if row.get("accepted") is not True or row.get("history_polar_agree") is not True:
        raise ValueError("Native receipt failed the isolated-wing numerical screen")
    if not np.allclose(row["outputs"], outputs, atol=1e-12, rtol=0):
        raise ValueError("Candidate labels differ from accepted native receipt")
    return row


def reference_convention(manifest):
    reference = manifest["reference_si"]
    if set(reference) != {"Sref", "cref", "bref", "Xcg", "Ycg", "Zcg", "MachStart", "ReCref", "Vinf", "Rho"}:
        raise ValueError("Unexpected aerodynamic reference convention")
    if not all(math.isfinite(number(v, k)) for k, v in reference.items()):
        raise ValueError("Nonfinite aerodynamic reference")
    if not manifest.get("drag_quantity", "").startswith("CDiw is induced drag"):
        raise ValueError("Archived drag metric is not native induced drag")
    return {"reference": reference, "mesh": manifest["mesh_span_chord"],
            "wake": {"nodes": manifest["wake_nodes"], "iterations": manifest["wake_iterations"],
                     "relaxation": manifest["wake_relaxation"]},
            "solver_version": manifest["solver"], "vspscript_sha256": manifest["vspscript_sha256"],
            "vspaero_sha256": manifest["vspaero_sha256"],
            "geometry_axes_units": manifest["geometry_axes_units"]}


def archive_records(path, *, matched):
    manifest_path = path.with_suffix(".json")
    manifest, manifest_sha = checked_document(manifest_path)
    sha = digest(path)
    upstream = Path(manifest["archive_source"])
    source, upstream_sha = checked_document(upstream)
    if sha != manifest["archive_sha256"] or upstream_sha != manifest["archive_source_sha256"]:
        raise ValueError(f"Native source checksum differs for {path}")
    contract = reference_convention(manifest)
    if source.get("reference", source.get("reference_si")) != contract["reference"]:
        raise ValueError(f"Archived source reference values differ for {path}")
    if matched and manifest["lift_target_tolerance"] != LIFT_TOLERANCE:
        raise ValueError(f"Archived lift tolerance differs in {path}")
    with np.load(path, allow_pickle=False) as archive:
        conditions = archive["conditions"]
        labels = archive["targets"]
        row_geometry = archive["case_geometry"]
        case_ids = archive["case_ids"].tolist()
        geometry_ids = archive["geometry_ids"].tolist()
        offsets = archive["offsets_over_chord"].tolist()
        expected = (*POINT_CONDITIONS, "target_cl") if matched else POINT_CONDITIONS
        if tuple(archive["condition_names"].tolist()) != expected or tuple(archive["target_names"].tolist()) != COEFFICIENTS:
            raise ValueError(f"Archived solver label schema differs for {path}")
    if (conditions.shape != (len(case_ids), len(expected)) or labels.shape != (len(case_ids), 3)
            or len(manifest["cases"]) != len(case_ids) or len(geometry_ids) != len(offsets)
            or len(set(case_ids)) != len(case_ids) or len(set(geometry_ids)) != len(geometry_ids)
            or len(row_geometry) != len(case_ids) or not shape_range(row_geometry, len(geometry_ids))
            or not np.isfinite(conditions).all() or not np.isfinite(labels).all()):
        raise ValueError(f"Archived geometry and case dimensions differ for {path}")
    if (not np.array_equal(conditions[:, 0], np.full(len(case_ids), contract["reference"]["MachStart"]))
            or not np.array_equal(conditions[:, 2], np.full(len(case_ids), contract["reference"]["ReCref"]))):
        raise ValueError(f"Archived Mach or Reynolds number differs for {path}")
    rows = [[] for _ in geometry_ids]
    receipt_cache = {}
    threads_seen = set()
    for index, evidence in enumerate(manifest["cases"]):
        folder = evidence["source_directory"]
        if folder not in receipt_cache:
            receipt_cache[folder] = verified_case(folder, evidence["source_hashes"])
        receipt, receipt_sha, solver, threads = receipt_cache[folder]
        if solver != contract["solver_version"] or receipt["id"] != evidence["native_case_id"]:
            raise ValueError(f"Archived solver trace or run ID differs for {folder}")
        threads_seen.add(threads)
        inputs = conditions[index, :3].tolist()
        expected_labels = labels[index].tolist()
        validated_row(receipt, inputs, expected_labels)
        point = {
            "case_id": case_ids[index], "actual_cl": expected_labels[0], "alpha_deg": inputs[1],
            "cdiw": expected_labels[1], "cmy": expected_labels[2], "receipt_path": folder,
            "native_receipt_sha256": receipt_sha, "solver_threads": threads,
        }
        if point["cdiw"] <= 0:
            raise ValueError(f"Archived native induced drag is not positive at {folder}")
        if matched:
            target = float(conditions[index, 3])
            if target not in CL_POINTS or abs(point["actual_cl"] - target) > LIFT_TOLERANCE:
                raise ValueError(f"Archived point misses adopted lift target at {folder}")
            point["target_cl"] = target
        rows[row_geometry[index]].append(point)
    key = "target_cl" if matched else "alpha_deg"
    records = []
    for gid, offset, points in zip(geometry_ids, offsets, rows, strict=True):
        points.sort(key=lambda p: p[key])
        if tuple(p[key] for p in points) != (CL_POINTS if matched else (0., 1., 2., 3.)):
            raise ValueError(f"Archived geometry {gid} has incomplete or duplicate {key} values")
        run_folder = Path(points[0]["receipt_path"])
        case_parent = run_folder.parent.parent if run_folder.name.startswith("attempt-") else run_folder.parent
        records.append({"candidate_id": case_parent.name, "geometry_id": gid, "source": path.name,
                        "offsets": offset_vector(offset), "points": points})
    provenance = {"archive": str(path.resolve()), "archive_sha256": sha,
                  "manifest": str(manifest_path.resolve()), "manifest_sha256": manifest_sha,
                  "acquisition_source": str(upstream.resolve()), "acquisition_source_sha256": upstream_sha,
                  "source_solver_threads": sorted(threads_seen), "source_geometry_count": len(records),
                  "source_case_rows": len(case_ids)}
    return records, contract, provenance, source


def shape_range(indices, size):
    return indices.ndim == 1 and indices.dtype.kind in "iu" and (indices >= 0).all() and (indices < size).all()


def frozen_operational(status_path, contract, expected_id=None):
    from .airfoil_continuous import measured, verify_receipt

    state, status_sha = checked_document(status_path)
    live, live_sha = checked_document(status_path.with_name("contract.json"))
    best = state["best_drag"]
    if not isinstance(best, dict) or (expected_id is not None and best["id"] != expected_id):
        raise ValueError("Operational reference snapshot differs from the expected captured leader")
    lineage = live["lineage"]
    if (live["mesh"] != contract["mesh"] or live["lift_targets"] != contract["target_cl"]
            or live["lift_tolerance"] != contract["lift_tolerance"]
            or (live["wake_nodes"], live["wake_iterations"], live["wake_relaxation"])
            != tuple(contract["wake"][key] for key in ("nodes", "iterations", "relaxation"))
            or lineage["model_sha256"] != contract["model_sha256"]
            or lineage["ref_sha256"] != contract["reference_deck_sha256"]
            or lineage["vspscript_sha256"] != contract["vspscript_sha256"]
            or lineage["vspaero_sha256"] != contract["vspaero_sha256"]):
        raise ValueError("Operational reference is from an unmatched native protocol")
    if measured(best, best) != (1., 0.):
        raise ValueError("Operational reference has incomplete same-lift measurements")
    points = []
    for point in best["points"]:
        verify_receipt(point)
        receipt, sha, solver, threads = verified_case(point["receipt_path"])
        if solver != contract["solver_version"]:
            raise ValueError("Operational reference solver version differs")
        inputs = [contract["reference"]["MachStart"], point["alpha_deg"], contract["reference"]["ReCref"]]
        validated_row(receipt, inputs, [point[key] for key in ("actual_cl", "cdiw", "cmy")])
        points.append({**point, "case_id": receipt["id"], "native_receipt_sha256": sha, "solver_threads": threads})
    from . import vspaero_airfoil_optimize_native as direct
    from . import vspaero_airfoil_study as study
    for point in points:
        direct.verify_inputs(Path(point["receipt_path"]) / "point.vspaero",
                             contract["reference"], [point["alpha_deg"]], study.THIN)
    offsets = offset_vector(best["offsets"])
    record = {"candidate_id": best["id"], "geometry_id": best["id"], "source": "captured-operational-leader",
              "offsets": offsets, "points": points}
    provenance = {
        "source": str(status_path.resolve()), "snapshot_sha256": status_sha,
        "source_status_updated": state.get("updated_utc"), "contract_sha256": live_sha,
        "captured_candidate": best["id"], "source_phase": state.get("phase"),
        "selection": "Lowest mean matched-lift drag ratio in the operational status at snapshot time.",
        "source_scope": "A frozen comparator. The independent running lane can subsequently improve.",
    }
    return record, provenance, float(live["pitch_preference"])


def envelope(records):
    fields = []
    for i, lift in enumerate(CL_POINTS):
        record = min(records, key=lambda row: row["points"][i]["cdiw"])
        point = record["points"][i]
        fields.append({"target_cl": lift, "cdiw": point["cdiw"], "drag_counts": 1e4 * point["cdiw"],
                       "candidate_id": record["candidate_id"], "geometry_id": record["geometry_id"],
                       "case_id": point["case_id"], "source": record["source"]})
    return fields


def add_ranking(record, limits, baseline):
    ratios = [point["cdiw"] / limit["cdiw"] for point, limit in zip(record["points"], limits, strict=True)]
    extra = [abs(point["cmy"]) - abs(ref["cmy"])
             for point, ref in zip(record["points"], baseline["points"], strict=True)]
    return {**record, "max_ratio": max(ratios), "mean_ratio": math.fsum(ratios) / len(ratios),
            "mean_cdiw": math.fsum(point["cdiw"] for point in record["points"]) / len(ratios),
            "max_extra_abs_cmy": max(extra)}


def matched_training_baseline(reference):
    """Select one measured training/reference geometry under the frozen native contract."""
    sources = reference["source_archives"]
    archives_by_name = {Path(source["archive"]).name: source for source in sources}
    ranked = [row for row in reference["ranked"] if row["source"] in archives_by_name]
    best = min(ranked, key=lambda row: (row["mean_cdiw"], row["geometry_id"]))
    return {
        "schema": "pavana-matched-training-baseline-v1",
        "scope": "Measured matched-lift native isolated-wing training/reference archives",
        "metric": "CDiw",
        "selection": "Lowest mean induced drag coefficient across all three signed lift targets for one geometry",
        "candidate_id": best["candidate_id"],
        "geometry_id": best["geometry_id"],
        "offsets": best["offsets"],
        "mean_cdiw": best["mean_cdiw"],
        "points": [{key: point[key] for key in ("target_cl", "actual_cl", "cdiw", "case_id", "native_receipt_sha256")}
                   for point in best["points"]],
        "native_contract": reference["native_contract"],
        "source": archives_by_name[best["source"]],
        "ranked_geometries": len(ranked),
        "all_training_data_beaten": False,
    }


def training_drag_comparison(points, baseline):
    """Summarize a matched native result in the same contract as its measured comparator."""
    if not points or len(points) != len(CL_POINTS):
        return None
    comparisons = []
    tolerance = baseline["native_contract"]["lift_tolerance"]
    for candidate, reference, target in zip(points, baseline["points"], CL_POINTS, strict=True):
        drag = number(candidate["cdiw"], "induced drag")
        lift = number(candidate["actual_cl"], "lift")
        if (candidate["target_cl"] != target or reference["target_cl"] != target
                or abs(lift - target) > tolerance or drag <= 0):
            return None
        ratio = drag / reference["cdiw"]
        comparisons.append({"target_cl": target, "candidate_cdiw": drag, "baseline_cdiw": reference["cdiw"],
                            "ratio": ratio, "improvement_percent": 100 * (1 - ratio)})
    ratios = [row["ratio"] for row in comparisons]
    return {"baseline_candidate_id": baseline["candidate_id"], "points": comparisons,
            "mean_improvement_percent": 100 * (1 - math.fsum(ratios) / len(ratios)),
            "improves_at_all_lift_points": all(ratio < 1 for ratio in ratios)}


def frontier(records, *, pitch=False):
    data = {}
    for record in records:
        values = tuple(p["cdiw"] for p in record["points"])
        if pitch:
            values += (record["max_extra_abs_cmy"],)
        data[record["geometry_id"]] = values
    front = []
    for item in records:
        key = item["geometry_id"]
        own = data[key]
        dominated = any(other != key and all(a <= b for a, b in zip(values, own, strict=True))
                        and any(a < b for a, b in zip(values, own, strict=True))
                        for other, values in data.items())
        if not dominated:
            front.append(item)
    return front


def literature_summary(path):
    registry, sha = checked_document(path)
    external = {
        "superwing": ("Integrated ADflow RANS total drag, lift and pitching moment at released swept-wing conditions.",
                      "A-71 VSPAERO CDiw is an induced component. External total-drag comparison needs matched RANS references and candidate conditions."),
        "optiwing3d": ("ADflow RANS sectional Cp and CL training pairs.",
                       "Drag normalization is unverified in the released Parquet. Pressure matching needs common geometry coordinates, flow conditions and a prescribed target."),
        "blendednet_plus_plus": ("Subsonic blended-wing-body FUN3D training planform and integrated coefficients.",
                                 "Neither geometry family nor operating conditions match A-71. The staged source contains no external held-out geometry or flow fields."),
    }
    cohorts = {}
    for key, source in registry["sources"].items():
        item = {"paper": source["paper"], "title": source["title"], "source": source.get("data"),
                "license": source.get("license"), "revision": source.get("revision"),
                "role": "method-only evidence"}
        if key in external:
            item["status"] = "open_unmatched"
            item["role"], item["evidence_gap"] = external[key]
        cohorts[key] = item
    return {"registry": str(path.resolve()), "registry_sha256": sha, "cohorts": cohorts,
            "section_research": "2D viscous section drag and wake-induced 3D wing drag require separate comparisons.",
            "all_training_data_beaten": False}


def build_reference(matched_archives=MATCHED_ARCHIVES, *, fixed_angle_archives=FIXED_ANGLE_ARCHIVES,
                    source_registry=LITERATURE_REGISTRY, aircraft_benchmark=AIRCRAFT_BENCHMARK,
                    operational_status=None, expected_operational_id=None):
    if not matched_archives:
        raise ValueError("Provide an original matched-lift archive")
    aircraft, aircraft_sha = checked_document(aircraft_benchmark)
    seen, training, sources, fixed_rows, fixed_sources = {}, [], [], [], []
    contract = None
    for path in map(Path, matched_archives):
        records, convention, provenance, upstream = archive_records(path, matched=True)
        if contract is None:
            lineage = upstream["lineage"]
            contract = {**convention, "target_cl": list(CL_POINTS), "lift_tolerance": LIFT_TOLERANCE,
                        "model_sha256": lineage["model_sha256"], "reference_deck_sha256": lineage["ref_sha256"],
                        "benchmark_sha256": aircraft_sha}
        for key, value in convention.items():
            if contract[key] != value:
                raise ValueError(f"Unmatched archive protocol at {path}: {key}")
        lineage = upstream.get("lineage", {})
        if upstream.get("model_sha256", lineage.get("model_sha256")) != contract["model_sha256"]:
            raise ValueError(f"Unmatched reference aircraft parent at {path}")
        for record in records:
            gid = record["geometry_id"]
            if gid in seen:
                other = seen[gid]
                values = lambda row: [(p["actual_cl"], p["cdiw"], p["cmy"]) for p in row["points"]]
                if record["offsets"] != other["offsets"] or not np.allclose(values(record), values(other), atol=1e-12, rtol=0):
                    raise ValueError(f"Archived repeats differ for {gid}")
                other.setdefault("repeat_evidence", []).append({"source": path.name, "points": record["points"]})
                continue
            seen[gid] = record
            training.append(record)
        sources.append(provenance)
    baseline, = (row for row in training if all(value == 0. for value in row["offsets"]))
    for path in map(Path, fixed_angle_archives):
        records, convention, provenance, _ = archive_records(path, matched=False)
        if any(contract[key] != value for key, value in convention.items()):
            raise ValueError(f"Out-of-convention fixed-angle archive: {path}")
        fixed_rows.extend(records)
        fixed_sources.append(provenance)
    fixed = []
    for angle in (0., 1., 2., 3.):
        items = [(row, p) for row in fixed_rows for p in row["points"] if p["alpha_deg"] == angle]
        if items:
            row, p = min(items, key=lambda item: item[1]["cdiw"])
            fixed.append({"alpha_deg": angle, "actual_cl": p["actual_cl"], "cdiw": p["cdiw"],
                          "geometry_id": row["geometry_id"], "case_id": p["case_id"], "source": row["source"]})
    stage_rows = list(training)
    op_envelope, op_provenance, pitch_preference = None, None, None
    if operational_status is not None:
        op, op_provenance, pitch_preference = frozen_operational(Path(operational_status), contract, expected_operational_id)
        op_envelope = envelope([op])
        stage_rows.append(op)
    effective = envelope(stage_rows)
    ranked = sorted((add_ranking(row, effective, baseline) for row in stage_rows),
                    key=lambda row: (row["max_ratio"], row["mean_ratio"], row["geometry_id"]))
    distinct_offsets = list(dict.fromkeys(tuple(row["offsets"]) for row in ranked))
    return {
        "schema": "pavana-wing-search-reference-v1",
        "scope": SCREEN_LABEL,
        "native_contract": contract,
        "offset_names": OFFSET_NAMES,
        "baseline": baseline,
        "training_envelope": envelope(training),
        "operational_envelope": op_envelope,
        "operational_snapshot": op_provenance,
        "envelope": effective,
        "ranked": ranked,
        "pareto_frontier": frontier(ranked),
        "drag_pitch_frontier": frontier(ranked, pitch=True),
        "seed_offsets": [list(v) for v in distinct_offsets],
        "pitch_preference_max_extra_abs_cmy": pitch_preference,
        "source_archives": sources,
        "fixed_angle": {"status": "separate_unmatched_lift", "archives": fixed_sources, "minima": fixed,
                        "reason": "Rows share angle of attack while lift varies with shape. A decrease at fixed angle cannot prove matched-lift improvement."},
        "matched_source_geometry_count": len(training),
        "matched_source_unique_rows": len(training) * len(CL_POINTS),
        "literature": literature_summary(Path(source_registry)),
        "aircraft_gate": {"benchmark": str(Path(aircraft_benchmark).resolve()), "benchmark_sha256": aircraft_sha,
                          "version": aircraft["version"], "status": "independent_checks_required",
                          "requirements": "Retain adopted aircraft geometry, fuel, loads, trim, mesh, wake, and mission verification. This isolated-wing screen cannot satisfy them."},
        "stopping_rule": "Strictly lower CDiw than every archived comparator at each matching CL point. "
                         "Report worst and mean per-lift ratios. The resulting screen pass only identifies a candidate for independent checks.",
    }


def compare_candidate(reference, candidate):
    """Compare a direct-solver native adapter record against the frozen drag envelope."""
    failed = {"screen_pass": False, "status": "ineligible", "max_ratio": None,
              "mean_ratio": None, "points": [], "verified_aircraft_pass": False,
              "all_training_data_beaten": False}
    from . import vspaero_airfoil_optimize_native as direct
    from . import vspaero_airfoil_study as study

    try:
        installed = candidate["native_contract"]
        declared = reference["native_contract"]
        for key in NATIVE_FIELDS:
            if installed[key] != declared[key]:
                raise ValueError(f"Native contract differs in {key}")
        if candidate["status"] != "matched" or reference["schema"] != "pavana-wing-search-reference-v1":
            raise ValueError("Candidate has no complete matched-lift solve")
        point_rows = candidate["matched_points"]
        if [point["target_cl"] for point in point_rows] != list(CL_POINTS):
            raise ValueError("Candidate does not contain all three adopted targets in order")
        geometry = candidate["geometry"]
        geometry_id = geometry["geometry_id"]
        if (not isinstance(geometry_id, str) or not re.fullmatch(r"[0-9a-f]{64}", geometry_id)
                or digest(geometry["model_path"]) != geometry["model_sha256"]
                or digest(geometry["samples_path"]) != geometry["samples_sha256"]):
            raise ValueError("Candidate geometry identity or artifact checksum differs")

        evidence_rows = []
        baseline = reference["baseline"]["points"]
        limits = reference["envelope"]
        for point, original, limit, lift in zip(point_rows, baseline, limits, CL_POINTS, strict=True):
            if (point["status"] != "matched" or point["geometry_id"] != geometry_id
                    or point["numerical_pass"] is not True or limit["target_cl"] != lift
                    or original["target_cl"] != lift):
                raise ValueError(f"Ineligible geometry, convergence or target evidence at CL={lift}")
            cl = number(point["actual_cl"], "candidate lift")
            alpha = number(point["alpha_deg"], "candidate angle")
            cdiw = number(point["cdiw"], "candidate induced drag")
            moment = number(point["cmy"], "candidate pitching moment")
            if cdiw <= 0 or abs(cl - lift) > declared["lift_tolerance"]:
                raise ValueError(f"Candidate missed positive drag or the lift tolerance at CL={lift}")
            receipt_sha = point["native_receipt_sha256"]
            if not isinstance(receipt_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", receipt_sha):
                raise ValueError(f"No immutable native receipt reference at CL={lift}")
            receipt, _, solver, threads = verified_case(point["receipt_path"], expected_receipt_hash=receipt_sha)
            if (solver != declared["solver_version"] or threads != installed["solver_threads"]
                    or receipt.get("section_fingerprint") != geometry_id):
                raise ValueError(f"Candidate native solver trace or geometry fingerprint differs at CL={lift}")
            ref = declared["reference"]
            direct.verify_inputs(Path(point["receipt_path"]) / "point.vspaero", ref, [alpha], study.THIN,
                                 wake_nodes=declared["wake"]["nodes"])
            validated_row(receipt, [ref["MachStart"], alpha, ref["ReCref"]], [cl, cdiw, moment])
            drag_limit = number(limit["cdiw"], "comparator induced drag")
            if drag_limit <= 0:
                raise ValueError("Frozen reference contains nonpositive drag")
            evidence_rows.append({
                "target_cl": lift, "actual_cl": cl, "alpha_deg": alpha,
                "cdiw": cdiw, "cmy": moment, "envelope_cdiw": drag_limit,
                "ratio": cdiw / drag_limit, "drag_count_delta": 1e4 * (cdiw - drag_limit),
                "cmy_delta_from_baseline": moment - original["cmy"],
                "extra_abs_cmy_from_baseline": abs(moment) - abs(original["cmy"]),
                "improves": cdiw < drag_limit, "reference_candidate_id": limit["candidate_id"],
                "native_receipt_sha256": receipt_sha,
            })
        ratios = [point["ratio"] for point in evidence_rows]
        screen = all(point["improves"] for point in evidence_rows)
        max_extra = max(point["extra_abs_cmy_from_baseline"] for point in evidence_rows)
        preference = reference["pitch_preference_max_extra_abs_cmy"]
        return {**failed, "screen_pass": screen, "status": "matched_envelope_beaten" if screen else "matched_envelope_not_beaten",
                "max_ratio": max(ratios), "mean_ratio": math.fsum(ratios) / len(ratios), "points": evidence_rows,
                "max_extra_abs_cmy": max_extra, "pitch_preference_met": None if preference is None else max_extra <= preference}
    except (KeyError, TypeError, ValueError, OSError, IndexError) as error:
        return {**failed, "reason": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched-archive", type=Path, action="append")
    parser.add_argument("--fixed-angle-archive", type=Path, action="append")
    parser.add_argument("--literature-registry", type=Path, default=LITERATURE_REGISTRY)
    parser.add_argument("--aircraft-benchmark", type=Path, default=AIRCRAFT_BENCHMARK)
    parser.add_argument("--operational-status", type=Path)
    parser.add_argument("--expected-operational-id")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = build_reference(
        args.matched_archive or MATCHED_ARCHIVES, fixed_angle_archives=args.fixed_angle_archive or FIXED_ANGLE_ARCHIVES,
        source_registry=args.literature_registry, aircraft_benchmark=args.aircraft_benchmark,
        operational_status=args.operational_status, expected_operational_id=args.expected_operational_id,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(reference, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"{args.output.resolve()} {digest(args.output)}")
    for p in reference["envelope"]:
        print(f"CL {p['target_cl']:.2f}: {p['drag_counts']:.7f} native drag counts from {p['candidate_id']}")


if __name__ == "__main__":
    main()

