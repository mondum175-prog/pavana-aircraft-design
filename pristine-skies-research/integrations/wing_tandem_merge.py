"""Merge independent native wing acquisitions only when solver conventions agree."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from .airfoil_tandem import sha256, write_json


CONVENTION_FIELDS = (
    "vspaero_sha256", "geometry_axes_units", "reference_si", "drag_quantity",
    "mesh_span_chord", "wake_nodes", "wake_iterations", "wake_relaxation", "fit_scope",
)


def require_matched_convention(reference, candidate):
    for name in CONVENTION_FIELDS:
        if name not in reference or reference[name] != candidate.get(name):
            raise ValueError(f"Native solver archives disagree about {name}")


def merge(archives, output, anchor_seed=None):
    if len(archives) < 2 or len(set(archives)) != len(archives):
        raise ValueError("Provide two or more distinct native archives")
    if output.exists() or output.with_suffix(".json").exists():
        raise ValueError("Choose a new native archive name")
    geometry, groups, cases, ids, conditions, targets, provenance = [], [], [], [], [], [], []
    metadata = None
    rows_seen = {}
    anchor_groups = {}
    with ExitStack() as files:
        for path in archives:
            manifest_path = path.with_suffix(".json")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            checksum = sha256(path)
            if checksum != manifest.get("archive_sha256"):
                raise ValueError(f"Native archive checksum mismatch: {path.name}")
            data = files.enter_context(np.load(path, allow_pickle=False))
            names = data["condition_names"].tolist(), data["target_names"].tolist()
            if metadata is None:
                metadata, condition_names, target_names = manifest, *names
                if anchor_seed is not None:
                    from .wing_tandem_train import WingCases
                    anchor = WingCases.load(path, anchor_seed)
                    anchor_groups = {
                        f"{path.stem}/{group}": name
                        for name, rows in anchor.splits.items()
                        for group in np.unique(anchor.groups[anchor.case_geometry[rows]])
                    }
            else:
                require_matched_convention(metadata, manifest)
                if names != (condition_names, target_names):
                    raise ValueError("Native condition and target columns must agree")
            row_map = []
            for surface, group in zip(data["geometry"], data["groups"].astype(str), strict=True):
                matches = [
                    i for i, prior in enumerate(geometry)
                    if np.allclose(prior, surface, rtol=0, atol=1e-6)
                ]
                if matches:
                    row_map.append(matches[0])
                else:
                    row_map.append(len(geometry))
                    geometry.append(surface)
                    groups.append(f"{path.stem}/{group}")
            accepted = 0
            for index, case_id, condition, result in zip(
                    data["case_geometry"], data["case_ids"].astype(str), data["conditions"], data["targets"], strict=True):
                slot = row_map[index]
                key = (slot, *condition.tolist())
                if key in rows_seen:
                    if not np.allclose(rows_seen[key], result, atol=2e-6, rtol=0):
                        raise ValueError(f"Same geometry and condition disagree: {case_id}")
                    continue
                rows_seen[key] = result
                ids.append(f"{path.stem}/{case_id}")
                conditions.append(condition)
                targets.append(result)
                cases.append(slot)
                accepted += 1
            provenance.append({
                "source": str(path.resolve()),
                "sha256": checksum,
                "manifest_sha256": sha256(manifest_path),
                "rows": len(data["case_geometry"]),
                "unique_rows_added": accepted,
            })
    output.parent.mkdir(parents=True, exist_ok=True)
    folds = {}
    if anchor_groups:
        assignment = np.asarray([anchor_groups.get(groups[i], "train") for i in cases])
        folds = {name: np.flatnonzero(assignment == name) for name in ("train", "validation", "test")}
    with output.open("xb") as handle:
        np.savez_compressed(
            handle, geometry=np.asarray(geometry), groups=np.asarray(groups),
            case_geometry=np.asarray(cases, dtype=np.int64), case_ids=np.asarray(ids),
            conditions=np.asarray(conditions), condition_names=np.asarray(condition_names),
            targets=np.asarray(targets), target_names=np.asarray(target_names), **folds,
        )
    write_json(output.with_suffix(".json"), {
        "schema": "pavana-native-3d-merged-v1",
        "archive_sha256": sha256(output),
        "geometries": len(geometry),
        "rows": len(cases),
        "anchor_split_seed": anchor_seed,
        **{key: metadata[key] for key in CONVENTION_FIELDS},
        "source_archives": provenance,
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--anchor-split-seed", type=int,
                        help="Preserve the first archive's validation and test groups while adding new training cases.")
    args = parser.parse_args(argv)
    merge(args.data, args.output, args.anchor_split_seed)


if __name__ == "__main__":
    main()

