"""Replay every installed A-71 thin-camber training geometry at exactly matched lift."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import replace
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np

from ps.core import VSP, digest, legacy, read, save, utc
from . import vspaero_airfoil_optimize_native as native
from . import vspaero_airfoil_study as study
from .airfoil_continuous import PRIOR, STATE, points_summary, verify_receipt
from .wing_search_resources import PHYSICAL_LIMIT_BYTES, physical_memory


OUTPUT = native.OUTPUT.parent / "training-matched"
TRAINING_DATASET = study.THIN.directory / "dataset.npz"
TRAINING_MANIFEST = study.THIN.directory / "manifest.json"
CHECKPOINTS = study.ROOT / "artifacts/airfoil_fivefold/vspaero-native"
MIN_FREE_DISK_BYTES = 24 * 1024 ** 3
HOST_HEADROOM_BYTES = 2_000_000_000
STARTUP_RESERVE_PER_CASE_BYTES = 400_000_000


def training_geometry_map():
    """Validate the dataset and the exact geometry membership of the installed five folds."""
    dataset_sha = digest(TRAINING_DATASET)
    manifest_sha = digest(TRAINING_MANIFEST)
    manifest = read(TRAINING_MANIFEST)
    if manifest["dataset_sha256"] != dataset_sha:
        raise ValueError("Native training archive no longer matches its manifest")
    with np.load(TRAINING_DATASET, allow_pickle=False) as archive:
        group_ids = set(archive["group_ids"].tolist())
    trained_in = {group: [] for group in group_ids}
    for fold in range(1, 6):
        checkpoint = CHECKPOINTS / f"fold-{fold}" / "checkpoint"
        metadata = read(checkpoint / "model.json")
        if (metadata["dataset_sha256"], metadata["dataset_manifest_sha256"]) != (dataset_sha, manifest_sha):
            raise ValueError(f"Fold {fold} uses a different training archive")
        split = read(checkpoint / "splits.json")
        groups = {key: set(split[key]["groups"]) for key in ("train", "validation", "test")}
        if set.union(*groups.values()) != group_ids or sum(map(len, groups.values())) != len(group_ids):
            raise ValueError(f"Fold {fold} partition diverges from the archive")
        for group in groups["train"]:
            trained_in[group].append(fold)
    records = {
        row["id"]: {
            "offsets": tuple(row[key] for key in native.PARAMETERS),
            "training_manifest_ordinal": row["ordinal"],
            "training_folds": trained_in[row["id"]],
        }
        for row in manifest["attempts"] if row["status"] == "accepted"
    }
    if set(records) != group_ids or any(not row["training_folds"] for row in records.values()):
        raise ValueError("Archived native geometries and installed training membership differ")
    if len({row["offsets"] for row in records.values()}) != len(records):
        raise ValueError("Training archive repeats a camber coordinate under a different geometry")
    return records


def verified_setup(geometries):
    manifest = read(TRAINING_MANIFEST)
    prior = read(PRIOR)
    frozen = read(STATE / "contract.json")
    lineage = {
        "model_sha256": digest(study.MODEL), "ref_sha256": digest(study.REFERENCE),
        "vspscript_sha256": digest(VSP / "vspscript.exe"),
        "vspaero_sha256": digest(VSP / "vspaero.exe"),
    }
    reference = study.references()
    protocol = {
        "lineage": lineage, "reference": reference, "targets_cl": list(native.TARGETS),
        "mesh": list(study.GRID), "wake_max_iterations": study.THIN.wake_iterations,
        "wake_nodes": study.WAKE_NODES, "wake_relaxation": study.THIN.wake_relaxation,
        "lift_tolerance": native.LIFT_TOLERANCE,
    }
    if any(prior[key] != value for key, value in protocol.items()):
        raise ValueError("Prior matched-lift evidence uses another solver protocol")
    if any(frozen[frozen_key] != protocol[key] for frozen_key, key in (
        ("lineage", "lineage"), ("lift_targets", "targets_cl"), ("mesh", "mesh"),
        ("wake_iterations", "wake_max_iterations"), ("wake_nodes", "wake_nodes"),
        ("wake_relaxation", "wake_relaxation"), ("lift_tolerance", "lift_tolerance"),
    )):
        raise ValueError("Live solver protocol differs from the matched replay")
    if (any(manifest[key] != lineage[key] for key in ("model_sha256", "vspscript_sha256", "vspaero_sha256"))
            or digest(manifest["reference_file"]) != lineage["ref_sha256"]
            or any(manifest[manifest_key] != protocol[key] for manifest_key, key in (
                ("reference", "reference"), ("mesh", "mesh"), ("wake_iterations", "wake_max_iterations"),
                ("wake_nodes", "wake_nodes"), ("wake_relaxation", "wake_relaxation"),
            ))):
        raise ValueError("Fixed-angle training archive uses another geometry or solver protocol")
    base = study.section(study.curves(study.wing_node(study.MODEL)[0])[study.STATION], study.X)
    with np.load(TRAINING_DATASET, allow_pickle=False) as archive:
        ids, shapes = archive["group_ids"], archive["shapes"]
        if not np.array_equal(archive["x"], study.X):
            raise ValueError("Training geometry grid changed")
        for group, row in geometries.items():
            geometry = study.perturb(base, *row["offsets"], study.THIN)
            if not np.allclose(shapes[ids == group], geometry, rtol=0, atol=1e-8):
                raise ValueError(f"Training geometry changed for {group}")
    return protocol, prior, base


def validate_result(result, base, offsets, stock):
    if result["status"] != "matched":
        raise ValueError("Replay lacks complete matched-lift evidence")
    if tuple(result[key] for key in native.PARAMETERS) != offsets:
        raise ValueError("Replay camber coordinates differ from the training geometry")
    geometry = study.perturb(base, *offsets, study.THIN)
    x = np.r_[study.X[::-1], study.X[1:]]
    y = np.r_[geometry[0, ::-1], geometry[1, 1:]]
    points = points_summary(result)["points"]
    for target, point in zip(native.TARGETS, points, strict=True):
        if (point["status"] != "matched" or point["target_cl"] != target
                or not 0 < point["cdiw"] < math.inf
                or abs(point["actual_cl"] - target) > native.LIFT_TOLERANCE):
            raise ValueError(f"Replay misses the accepted conditions at CL {target}")
        verify_receipt(point)
        actual = np.loadtxt(Path(point["receipt_path"]) / "section.dat", skiprows=1)
        if not np.allclose(actual, np.column_stack((x, y)), rtol=0, atol=1e-9):
            raise ValueError("Replay receipt section differs from the archived training geometry")
    cdiw = [point["cdiw"] for point in points]
    return math.fsum(cdiw) / len(cdiw), math.fsum(drag / ref for drag, ref in zip(cdiw, stock, strict=True)) / len(cdiw)


def run(geometries, protocol, prior, base):
    if not OUTPUT.resolve().is_relative_to(native.OUTPUT.parent.resolve()):
        raise ValueError("Replay output must remain in the isolated native optimum directory")
    legacy()
    cohort = replace(study.THIN, directory=OUTPUT.resolve())
    receipt_root = OUTPUT / "receipts"
    stock = [point["cdiw"] for point in prior["baseline"]["matched_points"]]
    existing = {
        tuple(result[key] for key in native.PARAMETERS): result for result in (prior["baseline"], *prior["candidates"])
        if result["status"] == "matched"
    }
    matched, failed = {}, {}
    pending = sorted(geometries, key=lambda group: geometries[group]["training_manifest_ordinal"], reverse=True)
    futures = {}

    def include(group, result):
        row = geometries[group]
        mean, ratio = validate_result(result, base, row["offsets"], stock)
        matched[group] = {
            **result, "training_geometry_id": group, "training_manifest_ordinal": row["training_manifest_ordinal"],
            "training_folds": row["training_folds"], "mean_cdiw": mean, "mean_cdiw_ratio_to_stock": ratio,
        }

    def replay(group):
        row = geometries[group]
        name = f"native-training-{row['training_manifest_ordinal']:02d}"
        for _ in range(2):
            result = native.evaluate(name, row["offsets"], base, protocol["reference"], cohort,
                                     native.TARGETS, protocol["lineage"], 240, solver_threads=1)
            if result["status"] == "matched":
                return result
        raise ValueError(result["sweep"].get("error") or "; ".join(
            point.get("error", "unmatched") for point in result["matched_points"] if point["status"] != "matched"
        ) or result["status"])

    def publish(phase, free):
        ranked = sorted(matched.values(), key=lambda row: (row["mean_cdiw"], row["training_geometry_id"]))
        save(OUTPUT / "summary.json", {
            "schema": "pavana-native-airfoil-training-replay-v1",
            "phase": phase, "updated_utc": utc(), "pid": os.getpid(), "free_disk_bytes": free,
            "minimum_free_disk_bytes": MIN_FREE_DISK_BYTES,
            **protocol, "training_dataset_path": str(TRAINING_DATASET), "training_dataset_sha256": dataset_sha,
            "training_manifest_path": str(TRAINING_MANIFEST), "training_manifest_sha256": manifest_sha,
            "reused_matched_summary_path": str(PRIOR), "reused_matched_summary_sha256": prior_sha,
            "expected_geometry_count": len(geometries), "matched_geometry_count": len(matched),
            "pending": pending, "active_geometry_ids": list(futures.values()), "failed": failed,
            "leader": ranked[0] if phase == "complete" else None,
            "ranked": ranked,
            "ranking_method": "Lowest arithmetic mean CDiw across all three exact lift points for one geometry",
            "scope": "Isolated wing induced-drag screen. Independent aircraft acceptance remains required.",
        })

    dataset_sha, manifest_sha, prior_sha = (digest(path) for path in (TRAINING_DATASET, TRAINING_MANIFEST, PRIOR))
    with study.lock(cohort), ThreadPoolExecutor(max_workers=4) as pool:
        for group in pending[:]:
            previous = existing.get(geometries[group]["offsets"])
            path = receipt_root / f"{group}.json"
            if previous is not None or path.is_file():
                include(group, previous if previous is not None else read(path))
                pending.remove(group)
        while pending or futures:
            free = shutil.disk_usage(OUTPUT).free
            disk_open = free >= MIN_FREE_DISK_BYTES
            total, available = physical_memory()
            headroom = PHYSICAL_LIMIT_BYTES - (total - available) - HOST_HEADROOM_BYTES
            memory_slots = max(0, headroom // STARTUP_RESERVE_PER_CASE_BYTES)
            while pending and disk_open and len(futures) < min(4, memory_slots):
                group = pending.pop()
                futures[pool.submit(replay, group)] = group
            phase = "running" if futures else "waiting_for_memory" if disk_open else "waiting_for_disk"
            publish(phase, free)
            if not futures:
                time.sleep(30)
                continue
            completed, _ = wait(futures, timeout=30, return_when=FIRST_COMPLETED)
            for future in completed:
                group = futures.pop(future)
                try:
                    result = future.result()
                    include(group, result)
                    save(receipt_root / f"{group}.json", result)
                except (ValueError, OSError, KeyError, StopIteration) as exc:
                    matched.pop(group, None)
                    failed[group] = str(exc)
        complete = not failed and len(matched) == len(geometries)
        publish("complete" if complete else "blocked", shutil.disk_usage(OUTPUT).free)
        return 0 if complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-inputs", action="store_true", help="Verify lineage and archived geometry without launching VSPAERO")
    args = parser.parse_args()
    geometries = training_geometry_map()
    protocol, prior, base = verified_setup(geometries)
    if args.verify_inputs:
        stock = [point["cdiw"] for point in prior["baseline"]["matched_points"]]
        offsets = {item["offsets"] for item in geometries.values()}
        checked = 0
        for item in (prior["baseline"], *prior["candidates"]):
            values = tuple(item[key] for key in native.PARAMETERS)
            if values in offsets and item["status"] == "matched":
                validate_result(item, base, values, stock)
                checked += 1
        print(f"Verified {len(geometries)} training geometries and {checked} reusable matched-lift receipts.")
        return 0
    return run(geometries, protocol, prior, base)


if __name__ == "__main__":
    raise SystemExit(main())

