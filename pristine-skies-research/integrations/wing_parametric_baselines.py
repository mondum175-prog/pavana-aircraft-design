"""Reproduce the BlendedNet++ tabular ablation and the local A-71 offset baselines."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn

from .airfoil_tandem import (
    ValidationBatches, aero_errors, chunks, normalized, optimize, save_weights,
    sha256, split_groups, write_json,
)


WORK = Path(__file__).resolve().parents[3] / "work/airfoil_tandem"
BUNDLE = WORK / "wing_3d"
SWEEPS = WORK / "wing_tandem_bridge/fixed_alpha_spanwise_01"
SEED = 197
BATCH = 256
WIDTH = 64


def load_checked(path, manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if sha256(path) != manifest["artifact_sha256" if "artifact_sha256" in manifest else "archive_sha256"]:
        raise ValueError(f"Archive checksum mismatch at {path}")
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}, manifest


def fit_mlp(features, labels, observations, names, splits, seed, epochs):
    fit = splits["train"]
    x, mean, scale = normalized(features, fit)
    y, y_mean, y_scale = normalized(labels, fit)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(x.shape[1], WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH), nn.SiLU(),
        nn.Linear(WIDTH, y.shape[1]),
    )
    rng = np.random.default_rng(seed)
    history = optimize(
        model,
        lambda: chunks(rng.permutation(fit), BATCH),
        ValidationBatches(torch.from_numpy(splits["validation"]), BATCH),
        lambda idx: (model(x[idx]) - y[idx]).square().mean(),
        epochs, names,
    )
    model.eval()
    metrics, predictions = {}, {}
    for key in ("validation", "test"):
        indices = splits[key]
        with torch.inference_mode():
            prediction = model(x[indices]).numpy() * y_scale + y_mean
        prediction[:, 1] = np.exp(prediction[:, 1])
        predictions[key] = prediction
        metrics[key] = aero_errors(prediction - observations[indices], ("cl", "cd_total", "cm_pitch"))
        metrics[key]["cd_total_mae_drag_counts"] = metrics[key]["cd_total"]["mae"] * 1e4
    return model.state_dict(), predictions, {
        "feature_mean": mean.tolist(), "feature_scale": scale.tolist(),
        "transformed_target_mean": y_mean.tolist(), "transformed_target_scale": y_scale.tolist(),
        "selected_epoch": min(history, key=lambda epoch: epoch["validation"])["epoch"],
        "metrics": metrics,
        "learning_curve": history,
    }


def blendednet_baseline(bundle, output, seed, epochs):
    path = bundle / "blendednetpp_train.npz"
    manifest_path = bundle / "blendednetpp_train.manifest.json"
    data, manifest = load_checked(path, manifest_path)
    if (not np.array_equal(np.sort(data["train"]), np.arange(len(data["targets"])))
            or len(data["validation"]) or len(data["test"]) or manifest["splits"]["test"]):
        raise ValueError("This experiment requires only the publisher training partition")
    geometry = data["geometry_params"][data["case_geometry"]]
    groups = data["groups"][data["case_geometry"]]
    conditions, outcomes = data["conditions"], data["targets"]
    if (geometry.shape[1] != 9 or conditions.shape[1] != 5
            or tuple(data["target_names"]) != ("cl", "cd_total", "cm_pitch")
            or np.any(outcomes[:, 1] <= 0) or not all(np.isfinite(x).all() for x in (geometry, conditions, outcomes))):
        raise ValueError("BlendedNet++ data do not match the parametric aerodynamic contract")
    splits = split_groups(groups, seed)
    _, exact_shape_ids = np.unique(geometry, axis=0, return_inverse=True)
    if any(np.intersect1d(exact_shape_ids[splits[a]], exact_shape_ids[splits[b]]).size
           for a, b in (("train", "test"), ("train", "validation"), ("validation", "test"))):
        raise ValueError("Exact duplicate geometry leaks across local splits")
    logits = outcomes.copy()
    logits[:, 1] = np.log(logits[:, 1])
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "scope": "Subsonic BlendedNet++ blended-wing-body FUN3D integrated coefficient prediction",
        "evaluation": "Geometry-group-disjoint local 70/15/15 split inside the publisher TRAIN partition",
        "publisher_test_used": False, "source": manifest["provenance"],
        "archive_sha256": sha256(path), "manifest_sha256": sha256(manifest_path),
        "implementation_sha256": sha256(Path(__file__)), "torch_version": torch.__version__,
        "seed": seed, "epochs_per_model": epochs, "hidden_widths": [WIDTH, WIDTH], "batch_size": BATCH,
        "training": "AdamW, normalized MSE on [CL, ln(CD), CM], lowest validation loss checkpoint",
        "flight_condition_fields": data["condition_names"].tolist(),
        "condition_min_max": dict(zip(data["condition_names"].tolist(),
                                      np.stack([conditions.min(0), conditions.max(0)], axis=1).tolist(), strict=True)),
        "geometry_fields": data["geometry_param_names"].tolist(),
        "local_splits": {key: {"cases": len(rows), "geometry_groups": len(np.unique(groups[rows]))}
                         for key, rows in splits.items()},
        "inputs_include_surface_coordinates": False,
        "models": {},
    }
    arrays = {"case_ids": data["case_ids"], "groups": groups, "observed": outcomes, **splits}
    for name, features in (
        ("conditions_only_mlp", conditions),
        ("planform_and_conditions_mlp", np.column_stack([conditions, geometry])),
    ):
        weights, prediction, metrics = fit_mlp(features.astype(np.float32), logits.astype(np.float32),
                                               outcomes, name, splits, seed, epochs)
        report["models"][name] = metrics
        checkpoint = output / f"{name}.pt"
        save_weights(checkpoint, weights)
        report["models"][name]["weights_sha256"] = sha256(checkpoint)
        arrays.update({f"{name}_{subset}": values for subset, values in prediction.items()})
    with NamedTemporaryFile(dir=output, suffix=".npz", delete=False) as handle:
        np.savez_compressed(handle, **arrays)
        pending = Path(handle.name)
    predictions_path = output / "local_split_and_predictions.npz"
    pending.replace(predictions_path)
    report["predictions_sha256"] = sha256(predictions_path)
    write_json(output / "report.json", report)
    return {name: model["metrics"]["test"] for name, model in report["models"].items()}


def spanwise_baseline(sweeps):
    archives, hashes = {}, {}
    for name in ("train", "heldout"):
        path = sweeps / f"a71_spanwise_{name}_fixed_alpha.npz"
        archives[name], manifest = load_checked(path, path.with_suffix(".json"))
        hashes[name] = manifest["archive_sha256"]
    train, test = archives["train"], archives["heldout"]
    if not set(train["geometry_ids"]).isdisjoint(test["geometry_ids"]):
        raise ValueError("Native fixed-alpha training and pilot geometry IDs overlap")
    scale = .0015
    by_alpha = {}
    linear, average = np.empty_like(test["targets"]), np.empty_like(test["targets"])
    for alpha in np.unique(test["conditions"][:, 1]):
        t, h = train["conditions"][:, 1] == alpha, test["conditions"][:, 1] == alpha
        def features(data, mask):
            return np.column_stack((np.ones(mask.sum()), data["offsets_over_chord"][data["case_geometry"][mask]] / scale))
        coefficients = np.linalg.lstsq(features(train, t), train["targets"][t], rcond=None)[0]
        by_alpha[str(alpha)] = coefficients.tolist()
        linear[h] = features(test, h) @ coefficients
        average[h] = train["targets"][t].mean(0)
    report = {
        "scope": "A-71 isolated-wing fixed-alpha thin-surface VSPAERO induced drag",
        "train": {"archive_sha256": hashes["train"], "geometries": len(train["geometry_ids"]),
                  "rows": len(train["targets"]), "geometry_ids": train["geometry_ids"].tolist()},
        "holdout": {"archive_sha256": hashes["heldout"], "geometries": len(test["geometry_ids"]),
                    "rows": len(test["targets"]), "geometry_ids": test["geometry_ids"].tolist()},
        "local_test_includes_archived_baseline": True,
        "model": "Separate ordinary least squares model at each alpha: Y = [1, six fore/aft camber offsets / 0.0015] × coefficients",
        "blind_baseline": "Separate mean of training labels at each alpha",
        "offset_order": ["root_fore", "root_aft", "kink_fore", "kink_aft", "tip_fore", "tip_aft"],
        "target_order": train["target_names"].tolist(),
        "coefficients_by_alpha": by_alpha,
        "metrics": {},
    }
    for name, predictions in (("offset_linear", linear), ("conditions_only_mean", average)):
        scores = aero_errors(predictions - test["targets"], report["target_order"])
        scores["cdiw_mae_drag_counts"] = scores["cdiw"]["mae"] * 1e4
        report["metrics"][name] = scores
    write_json(sweeps / "native_offset_baselines.json", report)
    return report["metrics"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--output", type=Path, default=BUNDLE / "blendednetpp_parametric_baseline")
    parser.add_argument("--sweeps", type=Path, default=SWEEPS)
    parser.add_argument("--epochs", type=int, default=45)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps({"native": spanwise_baseline(args.sweeps)}, indent=2), flush=True)
    print(json.dumps({"blendednetpp": blendednet_baseline(args.bundle, args.output, SEED, args.epochs)}, indent=2))
