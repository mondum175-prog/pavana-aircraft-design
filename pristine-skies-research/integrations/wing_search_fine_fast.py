"""Capture each fine-grid angle independently and verify the original matched-lift checks."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from threading import Lock

import numpy as np

from ps.core import digest, identity, legacy, read, save, utc
from . import wing_search_native as native
from . import vspaero_airfoil_optimize_native as direct
from . import vspaero_airfoil_study as study
from . import vspaero_wing_tandem_bridge as bridge


SCHEMA = "pavana-wing-fine-independent-angle-v1"
FIRST_BRACKET = (-1.25, .25)
EXPANSION = .75


def evaluate_fine_fast(run_root, offsets, *, parallel=2, on_progress=None, reserve=None):
    """Evaluate the existing fine meshes with 1–3 one-thread solver processes.

    The optional reserve factory returns a context manager granting one process slot.
    The optional progress callback receives serialized copies of persisted status.
    """
    if type(parallel) is not int or not 1 <= parallel <= 3:
        raise ValueError("Set between one and three parallel fine solver slots")
    legacy()
    flat = native.checked_offsets(offsets)
    offsets = tuple(zip(flat[::2], flat[1::2], strict=True))
    contracts = tuple(native.native_contract(mesh) for mesh in native.FINE_MESHES)
    design_id = identity({"parent": contracts[0]["model_sha256"], "offsets": flat})
    campaign_id = identity({"schema": SCHEMA, "design": design_id, "contracts": [c["id"] for c in contracts]})
    folder = Path(run_root).resolve() / f"fine-fast-{campaign_id[:24]}"
    folder.mkdir(parents=True, exist_ok=True)
    status_path = folder / "progress.json"
    state_lock = Lock()
    case_locks = {}
    active = {}
    counts = {"accepted": 0, "failed": 0, "cache_hits": 0}
    wing, _ = study.wing_node(study.MODEL)
    base = np.stack([study.section(curve, study.X) for curve in study.curves(wing)])
    proposal = bridge.spanwise_proposal(base, offsets)

    def progress(phase, key=None, current=None):
        with state_lock:
            if phase == "native_running":
                active[key] = current
            elif phase in counts:
                active.pop(key, None)
                counts[phase] += 1
            status = {
                "updated_utc": utc(), "phase": phase, "design_id": design_id,
                "campaign_id": campaign_id, "parallel": parallel, "active": list(active.values()),
                "angles": dict(counts), "result_path": str(folder / "result.json"),
            }
            save(status_path, status)
            if on_progress is not None:
                on_progress(status)

    def solve(mesh_index, angles):
        alpha, = angles
        alpha = round(float(alpha), 10) or 0.
        angles = (alpha,)
        contract = contracts[mesh_index]
        mesh_name = "x".join(map(str, contract["mesh"]))
        key = f"{mesh_name}:{alpha}"
        with state_lock:
            lock = case_locks.setdefault(key, Lock())
        with lock:
            case = folder / mesh_name / f"alpha-{identity(alpha)[:16]}"
            case.mkdir(parents=True, exist_ok=True)
            for saved in sorted(case.glob("attempt-*/result.json"), reverse=True):
                receipt = native.verify_attempt(saved.parent, read(saved), proposal, offsets, angles, contract)
                if receipt["status"] == "accepted":
                    progress("cache_hits")
                    return receipt
            used = [int(path.name.split("-")[-1]) for path in case.glob("attempt-*") if path.is_dir()]
            attempt = case / f"attempt-{max(used, default=0) + 1:03d}"
            with (nullcontext() if reserve is None else reserve()):
                progress("native_running", key, {"mesh": contract["mesh"], "alpha_deg": alpha,
                                                   "attempt_path": str(attempt), "started_utc": utc()})
                receipt = bridge.solve_spanwise(
                    attempt, offsets, base, angles, contract["reference"], mesh=tuple(contract["mesh"]),
                    wake_nodes=contract["wake"]["nodes"], timeout_s=None,
                )
            receipt = native.verify_attempt(attempt, receipt, proposal, offsets, angles, contract)
            progress(receipt["status"], key)
            return receipt

    def bound_actions(probes):
        actions = []
        for index, attempts in enumerate(probes):
            valid = [a["rows"][0] for a in attempts.values() if a["status"] == "accepted"]
            ordered = sorted(valid, key=lambda row: row["actual_alpha_deg"])
            if len(ordered) < 2:
                continue
            left, right = ordered[0], ordered[-1]
            if left["outputs"][0] > direct.TARGETS[0]:
                lower = max(-4., min(attempts) - EXPANSION)
                if lower not in attempts:
                    actions.append((index, lower))
            if right["outputs"][0] < direct.TARGETS[-1]:
                upper = min(10., max(attempts) + EXPANSION)
                if upper not in attempts:
                    actions.append((index, upper))
        return actions

    def add_brackets(executor, probes, actions):
        futures = [(index, alpha, executor.submit(solve, index, (alpha,))) for index, alpha in actions]
        for index, alpha, future in futures:
            probes[index][alpha] = future.result()

    with study.lock(replace(study.THIN, directory=folder)):
        progress("bracketing")
        try:
            probes = [{}, {}]
            with ThreadPoolExecutor(max_workers=parallel, thread_name_prefix="pavana-fine") as executor:
                add_brackets(executor, probes, [(i, alpha) for alpha in FIRST_BRACKET for i in range(len(contracts))])
                for _ in range(4):
                    additional = bound_actions(probes)
                    if not additional:
                        break
                    add_brackets(executor, probes, additional)
                brackets = [
                    [attempt["rows"][0] for _, attempt in sorted(group.items()) if attempt["status"] == "accepted"]
                    for group in probes
                ]
                progress("matching_lift")
                def match(index, target):
                    if len(brackets[index]) < 2:
                        return {"target_cl": target, "status": "unsupported", "error": "Fewer than two acceptable fine angle probes"}
                    result = direct.matched_point(target, brackets[index], lambda angles: solve(index, angles))
                    if result["status"] == "matched":
                        attempt = result["attempts"][-1]
                        result.update(geometry_id=attempt["section_fingerprint"],
                                      native_receipt_sha256=digest(Path(attempt["path"]) / "result.json"))
                    return result

                scheduled = [[executor.submit(match, i, target) for i in range(len(contracts))]
                             for target in direct.TARGETS]
                points = [[row[i].result() for row in scheduled] for i in range(len(contracts))]
        except BaseException:
            progress("interrupted")
            raise

        comparisons, source_paths, all_geometry_ids = [], [], set()
        for i, (contract, points_for_mesh) in enumerate(zip(contracts, points, strict=True)):
            mesh_name = "x".join(map(str, contract["mesh"]))
            source = folder / mesh_name / "result.json"
            geometry_ids = {p["geometry_id"] for p in points_for_mesh if p["status"] == "matched"}
            geometry_ids.update(a["section_fingerprint"] for a in probes[i].values() if a["status"] == "accepted")
            if len(geometry_ids) > 1:
                raise ValueError("Fine angle receipts use different installed wing geometry on one mesh")
            all_geometry_ids.update(geometry_ids)
            save(source, {
                "schema": SCHEMA, "design_id": design_id, "offsets": list(flat),
                "native_contract": contract, "angle_probe_receipts": list(probes[i].values()),
                "matched_points": points_for_mesh, "geometry_id": next(iter(geometry_ids), None),
                "status": "matched" if all(point["status"] == "matched" for point in points_for_mesh) else "not_matched",
            })
            source_paths.append(source)
        if len(all_geometry_ids) > 1:
            raise ValueError("Fine pair does not use the same installed wing geometry")
        limit = contracts[1]["mesh_drag_gap_limit"]
        for middle, fine in zip(*points, strict=True):
            if middle["status"] == fine["status"] == "matched":
                gap = abs(middle["cdiw"] - fine["cdiw"]) / abs(fine["cdiw"])
                comparisons.append({
                    "target_cl": fine["target_cl"], "mesh_19x49_cdiw": middle["cdiw"],
                    "mesh_25x65_cdiw": fine["cdiw"], "relative_gap": gap,
                    "within_limit": gap < limit,
                })
        result = {
            "schema": SCHEMA, "fine_adapter_sha256": digest(Path(__file__)),
            "design_id": design_id, "geometry_id": next(iter(all_geometry_ids), None),
            "wake_nodes": contracts[0]["wake"]["nodes"], "source_result_paths": list(map(str, source_paths)),
            "source_result_hashes": [digest(path) for path in source_paths],
            "relative_gap_limit": limit, "target_gaps": comparisons,
            "mesh_check_pass": len(comparisons) == len(direct.TARGETS)
                               and all(point["within_limit"] for point in comparisons),
            "full_aircraft_benchmark_verified": False,
            "result_path": str(folder / "result.json"),
        }
        save(folder / "result.json", result)
        progress("complete" if len(comparisons) == len(direct.TARGETS) else "incomplete")
        return result
