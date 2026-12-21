"""Evaluate a shape-held-out Wind AI Bench field ablation on verified shards."""

import argparse
import json
from uuid import uuid4

import numpy as np

from ps.core import digest, save
from .windai_field_pilot import (
    ALPHA, AUTHOR_CODE, BRANCH, FIELDS, REPORT, SOURCE_DOI, SOURCE_ETAG, STORE,
    TRAIN_ANGLES, TRAIN_FLUID_PER_ANGLE, author_lift_operator, checked_store,
    features, lift_errors, prepare,
)


FIT = (1721, 506, 1326, 1576)
VALIDATION = 1282
TEST = tuple(range(1770, 1830))
VARIANTS = ("distance_mlp", "wall_fourier_mlp")
OUTPUT = REPORT.with_name("field-cohort-report.json")
SEED = 11


def preflight(store):
    """Read immutable source receipts and verify each present shard by content hash."""
    ready, missing, invalid = {}, [], {}
    for shape in (*FIT, VALIDATION, *TEST):
        path = store / f"turb-re3m-{shape:04d}.npz"
        receipt = path.with_suffix(".json")
        if not (path.is_file() and receipt.is_file()):
            missing.append(shape)
            continue
        try:
            metadata = json.loads(receipt.read_bytes())
            if metadata != {"shape": shape, "etag": SOURCE_ETAG, "branch": BRANCH, "sha256": digest(path)}:
                raise ValueError("Shard differs from its pinned source receipt")
            ready[shape] = metadata["sha256"]
        except (OSError, ValueError, TypeError) as error:
            invalid[shape] = str(error)
    return ready, missing, invalid


class FieldMetrics:
    """Accumulate node-pooled scores and the authors' equal-weight case average."""

    def __init__(self, scale):
        self.scale = np.asarray(scale, dtype=np.float64)
        self.nodes = np.zeros(2, dtype=np.int64)
        self.cases = 0
        self.sums = np.zeros((2, len(FIELDS)))
        self.case_mse = np.zeros_like(self.sums)

    def add(self, prediction, reference, surface, cases):
        squared = (prediction.astype(np.float64) - reference) ** 2
        if not np.isfinite(squared).all():
            raise ValueError("Non-finite field residual")
        selected_cases = np.unique(cases)
        for region, mask in enumerate((surface, ~surface)):
            counts = np.bincount(cases[mask], minlength=len(ALPHA))[selected_cases]
            if np.any(counts == 0):
                raise ValueError("A field case is missing its surface or fluid region")
            case_sums = np.column_stack([
                np.bincount(cases[mask], weights=field[mask], minlength=len(ALPHA))[selected_cases]
                for field in squared.T
            ])
            self.nodes[region] += counts.sum()
            self.sums[region] += case_sums.sum(axis=0)
            self.case_mse[region] += (case_sums / counts[:, None]).sum(axis=0)
        self.cases += len(selected_cases)

    def report(self):
        regions = {}
        for i, name in enumerate(("surface", "fluid")):
            pooled = self.sums[i] / self.nodes[i]
            by_case = self.case_mse[i] / self.cases
            regions[name] = {
                "nodes": int(self.nodes[i]),
                "pooled_standardized_rmse": float(np.sqrt(np.mean(pooled / self.scale**2))),
                "case_weighted_standardized_rmse": float(np.sqrt(np.mean(by_case / self.scale**2))),
                "case_weighted_standardized_rmse_by_field": dict(zip(FIELDS, np.sqrt(by_case / self.scale**2), strict=True)),
                "pooled_source_rmse_by_field": dict(zip(FIELDS, np.sqrt(pooled), strict=True)),
            }
        return {"cases": self.cases, **regions}


def lift_summary(shapes):
    residuals = np.concatenate([np.asarray(row["predicted_cl"]) - row["source_cl"] for row in shapes])
    return {"cases": len(residuals), "author_code_case_average_absolute_error": float(np.abs(residuals).mean()),
            "pooled_rmse": float(np.sqrt(np.mean(residuals**2)))}


def scales(shards):
    """Set shared output normalization from full cropped fit-case nodes only."""
    count = 0
    total = np.zeros(len(FIELDS))
    squares = np.zeros(len(FIELDS))
    for path in shards:
        _, values, _, cases = prepare(path, training=False)
        values = values[cases < len(TRAIN_ANGLES)].astype(np.float64)
        total += values.sum(axis=0)
        squares += np.einsum("ij,ij->j", values, values)
        count += len(values)
    center = total / count
    return center.astype(np.float32), np.sqrt(np.maximum(squares / count - center**2, 1e-14)).astype(np.float32)


def fit_variant(train, validation, variant, y_center, y_scale, epochs, weights_path):
    import torch
    from torch import nn

    torch.manual_seed(SEED)
    points, values, wall, _ = train
    x = features(points, variant).astype(np.float32)
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-7)
    tx = torch.from_numpy((x - center) / scale)
    ty = torch.from_numpy((values - y_center) / y_scale)
    mask = torch.from_numpy(wall)
    layers = nn.Sequential(nn.Linear(x.shape[1], 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                           nn.Linear(64, len(FIELDS)))
    optimizer = torch.optim.AdamW(layers.parameters(), lr=1e-3)

    def predict(data):
        x = features(data, variant).astype(np.float32)
        with torch.inference_mode():
            standardized = torch.from_numpy((x - center) / scale)
            return torch.cat([layers(batch) for batch in standardized.split(8192)]).numpy() * y_scale + y_center

    best, best_weights, history = (float("inf"), 0), None, []
    vx, vy, vs, angles = validation
    for epoch in range(1, epochs + 1):
        layers.train()
        for rows in torch.randperm(len(tx)).split(1024):
            loss = (layers(tx[rows]) - ty[rows]).square().mean(dim=1)
            weight = mask[rows]
            objective = loss.masked_select(weight).sum() / weight.sum().clamp(min=1)
            objective += loss.masked_select(~weight).sum() / (~weight).sum().clamp(min=1)
            optimizer.zero_grad()
            objective.backward()
            optimizer.step()
        layers.eval()
        metrics = FieldMetrics(y_scale)
        metrics.add(predict(vx), vy, vs, angles)
        score = metrics.report()
        rank = float(np.mean([score[key]["case_weighted_standardized_rmse"] for key in ("surface", "fluid")]))
        history.append(rank)
        if rank < best[0]:
            best = (rank, epoch)
            best_weights = {key: value.detach().clone() for key, value in layers.state_dict().items()}
    layers.load_state_dict(best_weights)
    pending = weights_path.with_name(f".{weights_path.name}.{uuid4().hex}.pending")
    try:
        torch.save({"weights": best_weights, "x_mean": torch.from_numpy(center), "x_scale": torch.from_numpy(scale),
                    "y_mean": torch.from_numpy(y_center), "y_scale": torch.from_numpy(y_scale)}, pending)
        pending.replace(weights_path)
    finally:
        pending.unlink(missing_ok=True)
    return predict, {"selected_epoch": best[1], "validation_scores": history,
                     "weights_file": str(weights_path), "weights_sha256": digest(weights_path)}


def evaluate(epochs, hashes):
    import torch

    checked_store()
    torch.set_num_threads(1)
    paths = {shape: STORE / f"turb-re3m-{shape:04d}.npz" for shape in (*FIT, VALIDATION, *TEST)}
    y_center, y_scale = scales([paths[shape] for shape in FIT])
    train = tuple(np.concatenate(part) for part in zip(*(prepare(paths[shape], training=True) for shape in FIT), strict=True))
    validation = prepare(paths[VALIDATION], training=False)
    selection = validation[-1] < len(TRAIN_ANGLES)
    validation = tuple(array[selection] for array in validation)
    predictors, runs = {}, {}
    for variant in VARIANTS:
        predictors[variant], runs[variant] = fit_variant(
            train, validation, variant, y_center, y_scale, epochs, STORE / f"author-five-{variant}.pt",
        )
        print(f"{variant} checkpoints selected using shape {VALIDATION}", flush=True)
    del train, validation

    metrics = {variant: FieldMetrics(y_scale) for variant in VARIANTS}
    lift = {variant: [] for variant in VARIANTS}
    control = []
    for shape in TEST:
        points, values, surface, angles = prepare(paths[shape], training=False)
        with np.load(paths[shape], allow_pickle=False) as sample:
            cl = sample["cl"]
        operator = author_lift_operator(points, surface, angles)
        control.append(lift_errors(operator, values[:, -1], cl))
        for variant, predict in predictors.items():
            prediction = predict(points)
            metrics[variant].add(prediction, values, surface, angles)
            lift[variant].append(lift_errors(operator, prediction[:, -1], cl))
    for variant in VARIANTS:
        runs[variant].update(field=metrics[variant].report(), lift=lift_summary(lift[variant]))
    save(OUTPUT, {"schema": "pavana-windai-field-cohort-v1", "source_doi": SOURCE_DOI, "source_etag": SOURCE_ETAG,
                  "pinned_author_code": AUTHOR_CODE, "branch": BRANCH, "seed": SEED, "epochs": epochs,
                  "fit_shapes": list(FIT), "validation_shapes": [VALIDATION], "test_shapes": list(TEST),
                  "train_angles_deg": list(TRAIN_ANGLES), "validation_angles_deg": list(TRAIN_ANGLES),
                  "test_angles_deg": ALPHA.tolist(), "train_fluid_nodes_per_angle_max": TRAIN_FLUID_PER_ANGLE,
                  "shard_sha256": hashes, "fit_target_mean": y_center.tolist(), "fit_target_scale": y_scale.tolist(),
                  "panel_ground_truth_vorticity_control": lift_summary(control), "models": runs,
                  "scope": "Full released 60-shape holdout with a seed-11 five-shape fit and validation budget. Pointwise MLP ablation, supervised geometry disjoint, training-only normalization. Original random fit IDs and saved normalization are unavailable."})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Read-only verified shard inventory")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    ready, missing, invalid = preflight(STORE)
    print(json.dumps({"verified_count": len(ready), "required_count": 65, "missing": missing, "invalid": invalid}), flush=True)
    if args.check:
        return 0
    if missing or invalid:
        return 2
    evaluate(args.epochs, ready)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
