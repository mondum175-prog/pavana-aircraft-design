"""Compare tandem and CMA-ES in five geometry-disjoint airfoil folds."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from .airfoil_tandem import (
    Dataset, Inverse, PointNet, ShapeBasis, aero_errors, chunks, nearest_distance,
    sha256, training_run, write_json,
)


FORMAT = "pavana-airfoil-fivefold-v1"
FOLDS = 5
BUDGETS = (6, 30)
METHODS = ("tandem", "cma6", "cma30")


def partitions(groups, seed):
    sequence = np.random.default_rng(seed).permutation(np.unique(groups))
    if len(sequence) < 25:
        raise ValueError("The fivefold study requires at least 25 distinct geometry groups")
    for i, test in enumerate(np.array_split(sequence, FOLDS)):
        remaining = sequence[~np.isin(sequence, test)]
        calibration = np.random.default_rng(seed + i + 1).permutation(remaining)
        n = max(3, round(.125 * len(remaining)))
        membership = {"train": calibration[n:], "validation": calibration[:n], "test": test}
        yield {key: np.flatnonzero(np.isin(groups, values)) for key, values in membership.items()}


def normalizers(meta, device):
    def conditions(values):
        array = (values - np.asarray(meta["condition_mean"])) / np.asarray(meta["condition_scale"])
        return torch.as_tensor(array, dtype=torch.float32, device=device)

    def outcomes(values):
        array = np.asarray(values, dtype=np.float64).copy()
        array[..., meta["log_columns"]] = np.log(array[..., meta["log_columns"]])
        array = (array - np.asarray(meta["output_mean"])) / np.asarray(meta["output_scale"])
        return torch.as_tensor(array, dtype=torch.float32, device=device)

    def physical(values):
        array = values.detach().cpu().numpy() * np.asarray(meta["output_scale"]) + np.asarray(meta["output_mean"])
        array[..., meta["log_columns"]] = np.exp(array[..., meta["log_columns"]])
        return array

    return conditions, outcomes, physical


def operating_boards(data, rows):
    result = defaultdict(list)
    for row in rows:
        result[data.conditions[row].tobytes()].append(int(row))
    return result


def round_robin_rows(data, rows, rng):
    mach_index = next((i for i, name in enumerate(data.condition_names) if name.lower() == "mach"), None)
    recurrent = operating_boards(data, rows)
    repeated_cases = sum(len(board) for board in recurrent.values() if len(board) > 1)
    if repeated_cases < len(rows) * .5 and mach_index is not None:
        recurrent = defaultdict(list)
        for row in rows:
            recurrent[float(data.conditions[row, mach_index])].append(row)
    shape_strata = [rng.permutation(group) for group in recurrent.values()]
    order = rng.permutation(len(shape_strata))
    for depth in range(max(map(len, shape_strata))):
        for strata in order:
            if depth < len(shape_strata[strata]):
                yield int(shape_strata[strata][depth])


def select_goals(data, test, meta, c_all, y_all, reference, limit, seed):
    """Use goal labels for target specification and training-domain screening only."""
    lower = np.asarray(meta["output_min"])
    upper = np.asarray(meta["output_max"])
    c_lower = np.asarray(meta["condition_min"])
    c_upper = np.asarray(meta["condition_max"])
    c_tolerance = 1e-6 * np.maximum(1, np.maximum(np.abs(c_lower), np.abs(c_upper)))
    selected, used_groups, attempted = [], set(), 0
    candidate_order = np.fromiter(round_robin_rows(data, test, np.random.default_rng(seed)), dtype=np.int64)
    for candidates in chunks(candidate_order, 128):
        raw_y, raw_c = data.outputs[candidates], data.conditions[candidates]
        within_output = ((raw_y >= lower - 1e-6) & (raw_y <= upper + 1e-6)).all(1)
        within_conditions = ((raw_c >= c_lower - c_tolerance) & (raw_c <= c_upper + c_tolerance)).all(1)
        domain_candidates = candidates[within_output & within_conditions]
        if len(domain_candidates):
            coords = c_all[domain_candidates]
            joint = torch.cat((coords, y_all[domain_candidates]), dim=1)
            supported = (
                (nearest_distance(joint, reference) <= meta["joint_support_distance"])
                & (nearest_distance(coords, reference[:, :coords.shape[1]]) <= meta["condition_support_distance"] + 1e-5)
            ).cpu().numpy()
            permitted = set(domain_candidates[supported].tolist())
        else:
            permitted = set()
        for row in candidates:
            attempted += 1
            group = data.groups[row]
            if row in permitted and group not in used_groups:
                selected.append(int(row))
                used_groups.add(group)
                if len(selected) == limit:
                    return np.asarray(selected, dtype=np.int64), attempted
    return np.asarray(selected, dtype=np.int64), attempted


def archive_nominations(data, goals, test, predicted_shapes, valid):
    """Choose one exact-condition test record using only geometry and IDs."""
    boards = operating_boards(data, test)
    nomination = []
    for i, goal in enumerate(goals):
        if not valid[i]:
            nomination.append(None)
            continue
        board = np.asarray(boards[data.conditions[goal].tobytes()])
        candidates = board[data.groups[board] != data.groups[goal]]
        if not len(candidates):
            nomination.append(None)
            continue
        shapes = data.shapes[data.geometry_index[candidates]]
        distances = np.sqrt(np.square(shapes - predicted_shapes[i]).mean(axis=(1, 2)))
        closest = int(distances.argmin())
        nomination.append((int(candidates[closest]), float(distances[closest])))
    return nomination


def score_nominations(data, goals, nominations, y_all):
    scored = []
    for goal, choice in zip(goals, nominations, strict=True):
        if choice is None:
            scored.append(None)
            continue
        record, snap = choice
        if data.groups[record] == data.groups[goal] or not np.array_equal(data.conditions[record], data.conditions[goal]):
            raise ValueError("Invalid held-out archive nomination")
        error = data.outputs[record] - data.outputs[goal]
        score = (y_all[record] - y_all[goal]).square().mean().sqrt().item()
        scored.append({
            "row": record + 1,
            "group": str(data.groups[record]),
            "shape_rms_chord": snap,
            "score": score,
            "coefficient_errors": dict(zip(data.output_names, map(float, error), strict=True)),
        })
    return scored


def match_summary(records, score_class, lhs, rhs):
    values = []
    for goal in records:
        a, b = goal["methods"][lhs][score_class], goal["methods"][rhs][score_class]
        if score_class == "archive":
            a = a["score"] if a is not None else None
            b = b["score"] if b is not None else None
        if a is not None and b is not None:
            values.append((a, b))
    if not values:
        return {"paired": 0, "means": None, "wins": None, "mean_tandem_minus_cma": None}
    a, b = np.asarray(values).T
    differences = a - b
    return {
        "paired": len(a),
        "means": {lhs: float(a.mean()), rhs: float(b.mean())},
        "wins": {lhs: int((differences < -1e-8).sum()), rhs: int((differences > 1e-8).sum()),
                 "ties": int((np.abs(differences) <= 1e-8).sum())},
        "mean_tandem_minus_cma": float(differences.mean()),
        "median_tandem_minus_cma": float(np.median(differences)),
    }


def method_summary(records, names):
    result = {}
    for method in METHODS:
        tested = [row["methods"][method] for row in records]
        proxy = [row["proxy"] for row in tested if row["proxy"] is not None]
        archive = [row["archive"] for row in tested if row["archive"] is not None]
        errors = np.asarray([[row["coefficient_errors"][name] for name in names] for row in archive])
        result[method] = {
            "surrogate_calls": sum(row["calls"] for row in tested),
            "surrogate_covered": len(proxy),
            "surrogate_mean": float(np.mean(proxy)) if proxy else None,
            "archive_covered": len(archive),
            "archive_label_reads": len(archive),
            "archive_mean": float(np.mean([row["score"] for row in archive])) if archive else None,
            "archive_coefficients": aero_errors(errors, names) if len(archive) else None,
            "archive_mean_shape_snap": float(np.mean([row["shape_rms_chord"] for row in archive])) if archive else None,
        }
    return result


@torch.no_grad()
def evaluate_fold(data, split, args, fold, directory):
    from .airfoil_comparators import compare_goals

    model_dir = directory / "checkpoint"
    meta = json.loads((model_dir / "model.json").read_text(encoding="utf8"))
    saved_split = json.loads((model_dir / "splits.json").read_text(encoding="utf8"))
    if any(set(saved_split[part]["groups"]) != set(data.groups[rows]) for part, rows in split.items()):
        raise ValueError(f"Checkpoint fold membership does not match fold {fold}")
    if meta["dataset_sha256"] != args.dataset_sha256 or meta["dataset_manifest_sha256"] != args.manifest_sha256:
        raise ValueError(f"Checkpoint source lineage does not match fold {fold}")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    torch.set_float32_matmul_precision("highest")
    weights = torch.load(model_dir / "model.pt", map_location=device, weights_only=True)
    forward = PointNet(len(data.condition_names), len(data.output_names)).to(device).eval()
    forward.load_state_dict(weights["forward"])
    inverse = Inverse(len(data.condition_names), len(data.output_names), meta["modes"]).to(device).eval()
    inverse.load_state_dict(weights["inverse"])
    basis = ShapeBasis.from_weights(weights["basis"]).to(device)
    c_scale, y_scale, physical = normalizers(meta, device)
    c_all, y_all = c_scale(data.conditions), y_scale(data.outputs)
    train, test = split["train"], split["test"]
    joint_train = torch.cat((c_all[train], y_all[train]), dim=1)
    reference = weights["joint_reference"]
    if len(joint_train) != len(reference) or not torch.allclose(reference, joint_train, rtol=2e-6, atol=4e-6):
        raise ValueError(f"Rebuilt training reference differs in fold {fold}")
    goals, attempted = select_goals(data, test, meta, c_all, y_all, joint_train, args.goals, args.seed + fold)
    if not len(goals):
        raise ValueError(f"No geometry-disjoint supported goals in fold {fold}")
    target_c, target_y = c_all[goals], y_all[goals]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seed_started = time.perf_counter()
    seed_labels = torch.cat((target_c, target_y), dim=1)
    closest = torch.cdist(seed_labels, joint_train).argmin(1).cpu().numpy()
    start_rows = train[closest]
    seed_shapes = torch.as_tensor(data.shapes[data.geometry_index[start_rows]], device=device)
    initial = basis.encode(seed_shapes)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seed_seconds = time.perf_counter() - seed_started
    tolerance = 1e-6 * np.asarray(meta["output_scale"])
    bounds = (y_scale(np.asarray(meta["output_min"]) - tolerance),
              y_scale(np.asarray(meta["output_max"]) + tolerance))
    comparisons = compare_goals(
        forward, inverse, basis, weights["shape_reference"], initial, target_c, target_y,
        meta["shape_support_distance"], args.seed + 100 * fold,
        budgets=BUDGETS, response_bounds=bounds, batch_size=args.batch_size,
    )

    # Lock every archive choice before reading any chosen test response.
    nominations = {method: archive_nominations(data, goals, test, comparisons[method]["shapes"].cpu().numpy(),
                                                comparisons[method]["valid"].cpu().numpy())
                   for method in METHODS}
    observed = {method: score_nominations(data, goals, choices, y_all) for method, choices in nominations.items()}
    records = [{
        "target": {"row": int(goal + 1), "group": str(data.groups[goal]),
                   "conditions": dict(zip(data.condition_names, map(float, data.conditions[goal]), strict=True)),
                   "coefficients": dict(zip(data.output_names, map(float, data.outputs[goal]), strict=True))},
        "cma_training_seed_row": int(start_rows[i] + 1),
        "methods": {},
    } for i, goal in enumerate(goals)]
    for method in METHODS:
        result = comparisons[method]
        output = physical(result["predictions"])
        proxy = result["proxy_error"].sqrt().cpu().numpy()
        for i, row in enumerate(records):
            supported = bool(result["valid"][i])
            row["methods"][method] = {
                "proxy": float(proxy[i]) if supported else None,
                "predicted": dict(zip(data.output_names, output[i].tolist(), strict=True)) if supported else None,
                "calls": int(result["calls"]),
                "shape_retained_fraction": float(result["retained_fraction"][i]),
                "archive": observed[method][i],
            }
    training = json.loads((model_dir / "report.json").read_text(encoding="utf8"))
    paired = {f"{source}_{method}": match_summary(records, source, "tandem", method)
              for source in ("archive", "proxy") for method in METHODS[1:]}
    result = {
        "fold": fold, "goals": len(records), "scanned_test_records": attempted,
        "train_groups": len(saved_split["train"]["groups"]), "validation_groups": len(saved_split["validation"]["groups"]),
        "test_groups": len(saved_split["test"]["groups"]), "test_cases": len(test),
        "training_seconds": training["seconds"], "forward_holdout_errors": training["forward_test"],
        "search_seconds": {method: float(comparisons[method]["wall_seconds"]) for method in METHODS},
        "cma_seed_lookup_seconds": seed_seconds,
        "methods": method_summary(records, data.output_names), "paired": paired, "targets": records,
        "checkpoint_sha256": sha256(model_dir / "model.pt"),
    }
    write_json(directory / "comparison.json", result)
    print(f"Fold {fold} compared {len(records)} targets, "
          f"{paired['archive_cma30']['paired']} have a paired exact-condition archive result", flush=True)
    return result


def aggregate(data, args, results):
    records = [row for fold in results for row in fold["targets"]]
    paired = {f"{source}_{method}": match_summary(records, source, "tandem", method)
              for source in ("archive", "proxy") for method in METHODS[1:]}
    for label, entry in paired.items():
        deltas = [fold["paired"][label]["mean_tandem_minus_cma"] for fold in results
                  if fold["paired"][label]["mean_tandem_minus_cma"] is not None]
        entry["folds_favoring_tandem"] = sum(delta < -1e-8 for delta in deltas)
        entry["folds_favoring_cma"] = sum(delta > 1e-8 for delta in deltas)
        entry["mean_fold_delta_range"] = [min(deltas), max(deltas)] if deltas else None
    report = {
        "format": FORMAT, "dataset_sha256": args.dataset_sha256, "distinct_shapes": len(data.shapes),
        "dataset_cases": len(data.outputs), "goals": len(records), "methods": method_summary(records, data.output_names),
        "paired": paired,
        "folds": [{k: v for k, v in fold.items() if k != "targets"} for fold in results],
        "mean_candidate_search_ms_per_goal": {
            method: 1000 * sum(fold["search_seconds"][method] + (fold["cma_seed_lookup_seconds"] if method != "tandem" else 0)
                               for fold in results) / len(records) for method in METHODS
        },
        "native_solver_calls": 0,
    }
    write_json(args.output / "summary.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "folds"}, indent=2), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=["all", "fit", "compare"], default="all")
    parser.add_argument("--goals", type=int, default=96)
    parser.add_argument("--forward-epochs", type=int, default=65)
    parser.add_argument("--inverse-epochs", type=int, default=36)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--modes", type=int, default=12)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args(argv)
    if args.goals < 1:
        parser.error("--goals must be positive")
    args.dataset_sha256, args.manifest_sha256 = sha256(args.dataset), sha256(args.manifest)
    data = Dataset.load(args.dataset)
    folds = list(partitions(data.groups, args.seed))
    if not np.array_equal(np.sort(np.concatenate([fold["test"] for fold in folds])), np.arange(len(data.outputs))):
        raise ValueError("The outer test folds do not partition all cases")
    provenance = {
        "format": FORMAT,
        "dataset_sha256": args.dataset_sha256, "dataset_manifest_sha256": args.manifest_sha256,
        "seed": args.seed, "goal_limit_each_fold": args.goals, "forward_epochs": args.forward_epochs,
        "inverse_epochs": args.inverse_epochs, "batch_size": args.batch_size, "modes": args.modes,
        "folds": [{"fold": n + 1, "test_groups": np.unique(data.groups[split["test"]]).tolist()}
                  for n, split in enumerate(folds)],
        "primary": "Paired top-one exact-condition held-out archive normalized response RMSE per goal, tandem vs CMA-ES 30",
        "secondary": "CMA-ES 6 prefix and same frozen surrogate goal fit. Results without matches have no archive winner.",
        "archive_budget": "One geometry-only nomination per eligible goal and method, with CFD labels revealed after choices are fixed.",
        "coverage": "All selected goals count. Unsupported outputs and absent exact-condition archive alternatives abstain. Paired score uses jointly covered goals.",
        "search": "Same in-fold PointNet, shape basis, geometry projection, condition/response range, and response objective. Tandem assesses three, CMA-ES assesses 6 and 30.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = args.output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text(encoding="utf8")) != provenance:
        raise ValueError("An existing run directory has a different comparison protocol")
    write_json(protocol, provenance)
    results = []
    for n, split in enumerate(folds, 1):
        directory = args.output / f"fold-{n}"
        model_dir = directory / "checkpoint"
        if args.stage != "compare" and not (model_dir / "report.json").is_file():
            fit_args = argparse.Namespace(**vars(args))
            fit_args.output = model_dir
            print(f"Fitting geometry fold {n}/{FOLDS}", flush=True)
            training_run(fit_args, data=data, folds=split, print_report=False)
        if args.stage != "fit":
            results.append(evaluate_fold(data, split, args, n, directory))
    if results:
        aggregate(data, args, results)


if __name__ == "__main__":
    main()
