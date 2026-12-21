"""Test cruise-anchored drag prediction against the published SuperFoil VT-DD split."""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from ps.core import save

from .airfoil_data_transonic import ALPHA, ASSETS, GEOMETRY_ID, MACH, PUBLISHED_CD, REPOSITORY, REVISION
from .airfoil_paper_benchmark import WORK, digest


TRAIN_ROWS_NAME = "superfoil-vtdd-train-rows.txt"
TRAIN_ROWS_SHA256 = "efb6ac40bba5cf1e176a380161608bf7d16eaca281b6ef5e9597e2693deb315a"
TRAIN_ROWS_URL = f"{REPOSITORY}/resolve/{REVISION}/VT/VT-DD/traindataindex.txt"
OUTPUT_DIR = "superfoil-vtdd-prediction"
VERSION = "pavana-vtdd-cruise-anchored-drag-v1"
PUBLISHER_CASE_MAE_CD = .000183
PUBLISHER_MEAN_MAE_CD = .000096
MACH_GRID = np.arange(71, 77) / 100.
SCALE_CD = .003
SAMPLE_CONTOUR = np.unique(np.round(np.linspace(0, 400, 101)).astype(int))
CRUISE_ROW_LABEL = 0


def source_data(state_dir):
    indices = state_dir / TRAIN_ROWS_NAME
    paths = (WORK / "transonic/vt-dd-index.npy", WORK / "transonic/vt-dd-surface.npy")
    if digest(indices) != TRAIN_ROWS_SHA256:
        raise ValueError("Unexpected publisher training-case list")
    for path in paths:
        if digest(path) != ASSETS[path.name][1]:
            raise ValueError(f"Publisher asset checksum mismatch: {path}")
    index, surface = [np.load(path, allow_pickle=False, mmap_mode="r") for path in paths]
    train = np.loadtxt(indices, dtype=int)
    if index.shape != (17386, 13) or surface.shape != (17386, 3, 401):
        raise ValueError("Publisher raw arrays have different dimensions")
    if len(train) != 14304 or len(np.unique(train)) != len(train) or min(train) != 0 or max(train) >= len(index):
        raise ValueError("Invalid publisher training rows")
    test = np.setdiff1d(np.arange(len(index)), train)
    group, membership = np.unique(index[:, GEOMETRY_ID].astype(int), return_inverse=True)
    if np.intersect1d(membership[train], membership[test]).size:
        raise ValueError("Publisher train/test geometries overlap")
    cruise = np.flatnonzero(index[:, 1] == CRUISE_ROW_LABEL)
    cruise = cruise[np.argsort(membership[cruise])]
    if len(cruise) != len(group) or not np.array_equal(membership[cruise], np.arange(len(group))):
        raise ValueError("Could not find one cruise prior per publisher geometry")
    if not np.array_equal(index[cruise, MACH], index[cruise, 4]):
        raise ValueError("Cruise prior case is at a different Mach number")

    # Inputs use only geometry, requested Mach, and the source cruise solve.
    cruise_surface = np.asarray(surface[cruise, :, :][:, :, SAMPLE_CONTOUR], dtype=np.float32)
    cruise_surface = cruise_surface.reshape(len(cruise), -1)
    cruise_mach = index[cruise, MACH].astype(np.float32)
    cruise_drag = index[cruise, PUBLISHED_CD].astype(np.float32)
    delta_mach = np.asarray(index[:, MACH] - index[cruise[membership], MACH], dtype=np.float32)
    geometry_features = np.column_stack((
        cruise_surface, cruise_mach, cruise_drag, index[cruise, ALPHA].astype(np.float32),
    ))
    features = np.column_stack((
        geometry_features[membership], index[:, MACH].astype(np.float32), delta_mach,
    ))
    baseline = cruise_drag[membership]
    target = np.asarray(index[:, PUBLISHED_CD], dtype=np.float32)
    return index, train, test, membership, features, baseline, target, delta_mach


class DragPredictor(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.regressor = nn.Sequential(
            nn.Linear(inputs, 160), nn.SiLU(),
            nn.Linear(160, 128), nn.SiLU(),
            nn.Linear(128, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, inputs, delta):
        return self.regressor(inputs).squeeze(-1) * delta


def build_checkpoint(features, labels, delta, training_rows, groups, seed, epochs):
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    training_groups = generator.permutation(np.unique(groups[training_rows]))
    validation = training_rows[np.isin(groups[training_rows], training_groups[:round(.1 * len(training_groups))])]
    fit = training_rows[~np.isin(training_rows, validation)]
    mean, scale = features[fit].mean(0), features[fit].std(0)
    scale = np.where(scale > 1e-7, scale, 1.).astype(np.float32)
    x = torch.from_numpy((features - mean) / scale)
    y, dm = torch.from_numpy(labels), torch.from_numpy(delta)
    model = DragPredictor(features.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0002)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=.55)
    best_validation, best_epoch, best_state = float("inf"), None, None
    for epoch in range(epochs):
        model.train()
        order = generator.permutation(fit)
        for start in range(0, len(order), 384):
            row = order[start:start + 384]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.smooth_l1_loss(model(x[row], dm[row]), y[row], beta=.06)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            error = torch.mean(torch.abs(model(x[validation], dm[validation]) - y[validation])).item()
        scheduler.step(error)
        if error < best_validation:
            best_validation, best_epoch = error, epoch + 1
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if epoch % 10 == 9 or epoch == 0:
            print(f"Epoch {epoch + 1}: inner validation MAE {error * SCALE_CD * 10_000:.3f} drag counts", flush=True)
        if epoch + 1 - best_epoch >= 35:
            break
    return {
        "mean": torch.from_numpy(mean), "scale": torch.from_numpy(scale),
        "state": best_state, "seed": seed, "fit_shapes": len(np.unique(groups[fit])),
        "inner_validation_shapes": len(np.unique(groups[validation])),
        "inner_validation_cd_mae": best_validation * SCALE_CD, "selected_epoch": best_epoch,
    }


def prediction(weights, features, baseline, delta):
    model = DragPredictor(features.shape[1]).eval()
    model.load_state_dict(weights["state"])
    x = (torch.from_numpy(features) - weights["mean"]) / weights["scale"]
    with torch.inference_mode():
        residual = model(x, torch.from_numpy(delta)).numpy() * SCALE_CD
    return (baseline + residual).astype(np.float64)


def score(index, rows, values):
    mach = index[rows, MACH]
    shape = index[rows, GEOMETRY_ID].astype(int)
    truth = index[rows, PUBLISHED_CD]
    error = abs(values - truth)
    by_shape, exact_multipoint, interpolated_multipoint = [], [], []
    for geom in np.unique(shape):
        keep = np.flatnonzero(shape == geom)
        by_shape.append(abs(values[keep].mean() - truth[keep].mean()))
        stations, inverse = np.unique(mach[keep], return_inverse=True)
        group_predicted = np.bincount(inverse, weights=values[keep]) / np.bincount(inverse)
        group_reference = np.bincount(inverse, weights=truth[keep]) / np.bincount(inverse)
        if stations[0] > MACH_GRID[0] or stations[-1] < MACH_GRID[-1]:
            continue
        mean_error = abs(np.mean(np.interp(MACH_GRID, stations, group_predicted)
                                 - np.interp(MACH_GRID, stations, group_reference)))
        if np.isin(MACH_GRID, stations).all():
            exact_multipoint.append(mean_error)
        else:
            interpolated_multipoint.append(mean_error)
    offdesign = index[rows, 1] != CRUISE_ROW_LABEL
    return {
        "rows": len(rows), "geometries": len(by_shape),
        "cd_mae_all_rows": float(error.mean()),
        "cd_mae_without_cruise_rows": float(error[offdesign].mean()),
        "mean_cd_mae_per_geometry_publisher_rows": float(np.mean(by_shape)),
        "mean_cd_mae_paper_six_mach_exact": float(np.mean(exact_multipoint)),
        "mean_cd_mae_paper_six_mach_bracketed": float(np.mean(exact_multipoint + interpolated_multipoint)),
        "exact_six_mach_geometry_count": len(exact_multipoint),
        "additional_interpolated_geometry_count": len(interpolated_multipoint),
        "nonpositive_predicted_cd_rows": int((values <= 0).sum()),
    }


@lru_cache(maxsize=3)
def _verify_prediction(state_dir, file_versions):
    """Reproduce scores from the frozen model and exact source rows once per checkpoint."""
    folder = state_dir / OUTPUT_DIR
    checkpoint, predictions = folder / "model.pt", folder / "heldout-predictions.npz"
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    if report["format"] != VERSION or digest(checkpoint) != report["checkpoint_sha256"]:
        raise ValueError("Model does not match the prediction report")
    if digest(predictions) != report["heldout_predictions_sha256"]:
        raise ValueError("Reported prediction trace has changed")
    index, train, test, groups, features, baseline, _, dm = source_data(state_dir)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    with np.load(predictions, allow_pickle=False) as trace:
        if not np.array_equal(test, trace["source_row"]) or not np.array_equal(
                index[test, PUBLISHED_CD], trace["target_cd"]):
            raise ValueError("Prediction trace does not cover the exact source holdout")
        values = prediction(weights, features[test], baseline[test], dm[test] / .05)
        if not np.allclose(values, trace["predicted_cd"], atol=1e-8, rtol=0.):
            raise ValueError("Frozen model replay does not match the prediction trace")
    measured = score(index, test, values)
    all_case_win = measured["cd_mae_all_rows"] < PUBLISHER_CASE_MAE_CD - .0000005
    return {
        "status": "replayed",
        "report_path": str(folder / "report.json"),
        "author_test_rows": len(test), "author_test_geometries": len(np.unique(groups[test])),
        "fit_author_training_rows": len(train),
        "measured_cd_mae": measured["cd_mae_all_rows"],
        "measured_cd_mae_without_cruise": measured["cd_mae_without_cruise_rows"],
        "published_cd_mae": PUBLISHER_CASE_MAE_CD,
        "lower_than_published_all_case_cd_mae": all_case_win,
        "mean_cd_mae_publisher_sampled_rows": measured["mean_cd_mae_per_geometry_publisher_rows"],
        "mean_cd_mae_exact_six_mach_test_geometries": measured["mean_cd_mae_paper_six_mach_exact"],
        "exact_six_mach_test_geometries": measured["exact_six_mach_geometry_count"],
        "comparability_note": "A scalar cruise-drag prior from the same author CFD case is included. The exact six-Mach average covers a subset of author test geometries.",
    }


def verified_prediction_status(state_dir):
    folder = state_dir / OUTPUT_DIR
    files = [state_dir / TRAIN_ROWS_NAME, folder / "model.pt", folder / "heldout-predictions.npz", folder / "report.json"]
    if not all(path.is_file() for path in files):
        return {"status": "pending", "publisher_row_split_available": files[0].is_file()}
    versions = tuple((stat.st_size, stat.st_mtime_ns) for stat in (path.stat() for path in files))
    try:
        return _verify_prediction(state_dir.resolve(), versions)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        return {"status": "invalid", "error": str(error)}


def run(state_dir, epochs, seed):
    torch.set_num_threads(2)
    path = state_dir / OUTPUT_DIR
    path.mkdir(parents=True, exist_ok=True)
    checkpoint = path / "model.pt"
    if checkpoint.exists():
        raise FileExistsError(f"Study is frozen at {checkpoint}. Use a separate output directory for a new study.")
    start = time.perf_counter()
    index, train, test, groups, features, baseline, target, dm = source_data(state_dir)
    weights = build_checkpoint(features, (target - baseline) / SCALE_CD, dm / .05, train, groups, seed, epochs)
    train_seconds = time.perf_counter() - start
    temporary = path / "model.pt.part"
    torch.save(weights, temporary)
    os.replace(temporary, checkpoint)

    # Reveal the publisher's test labels only for this assessment after the model is frozen.
    start = time.perf_counter()
    values = prediction(weights, features[test], baseline[test], dm[test] / .05)
    inference_seconds = time.perf_counter() - start
    test_score = score(index, test, values)
    output = path / "heldout-predictions.npz"
    np.savez_compressed(output, source_row=test, predicted_cd=values, target_cd=index[test, PUBLISHED_CD])
    result = {
        "format": VERSION, "source_train_rows_url": TRAIN_ROWS_URL, "source_train_rows_sha256": TRAIN_ROWS_SHA256,
        "author_table": "Yang et al. 2026 Table 1, GS-ED",
        "author_cd_mae_all": PUBLISHER_CASE_MAE_CD, "author_mean_cd_mae": PUBLISHER_MEAN_MAE_CD,
        "train_source_rows": len(train), "train_source_shapes": len(np.unique(groups[train])),
        "inner_validation_seed": seed, "requested_epochs": epochs, "selected_epoch": weights["selected_epoch"],
        "inner_validation_cd_mae": weights["inner_validation_cd_mae"],
        "train_seconds": train_seconds, "inference_seconds": inference_seconds,
        "inputs": ["target Mach", "cruise surface geometry, Cp and Cf", "cruise Mach, incidence and Cd"],
        "test_score": test_score,
        "checkpoint_sha256": digest(checkpoint), "heldout_predictions_sha256": digest(output),
        "exact_author_split": True, "paper_optimization_result_verified": False,
        "main_metric_comparison": "All official held-out CFD drag coefficients, including each cruise point. Explicit cruise Cd is from the same allowed prior solve.",
        "multipoint_comparison": "Per-geometry mean coefficient errors are shown over actual publisher cases and separately over Mach .71-.76 where all six cases exist.",
    }
    save(path / "report.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, default=WORK / "continuous")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--seed", type=int, default=183)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 400:
        parser.error("Use between 1 and 400 epochs")
    run(args.state_dir, args.epochs, args.seed)


if __name__ == "__main__":
    main()
