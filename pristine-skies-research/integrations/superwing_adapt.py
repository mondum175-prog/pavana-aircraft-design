"""Adapt PAVANA's section encoder to SuperWing integrated RANS coefficients."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .airfoil_tandem import PointNet, chunks, copy_weights, cosine_grid, normalized, save_weights, sha256, write_json


TARGETS = ("cl_surface", "cd_surface_total", "cm_z_surface")
EXTERNAL_PAPER = "https://arxiv.org/html/2512.14397v1"
SEED = 7107


def section_profiles(coefficients, root_thickness):
    """Sample the authors' root-section CST geometry on the PAVANA chord grid."""
    x = cosine_grid().astype(np.float64)
    bernstein = np.array([math.comb(9, n) * x ** n * (1 - x) ** (9 - n) for n in range(10)])
    basis = bernstein * np.sqrt(x) * (1 - x)
    profiles = coefficients.reshape(-1, 2, 10) @ basis
    separation = profiles[:, 0] - profiles[:, 1]
    thickest = np.argmax(separation, axis=1)
    # The published simulation mesh sets 0.008 chord trailing-edge thickness.
    tail = .008
    scale = (root_thickness - tail * x[thickest]) / separation[np.arange(len(profiles)), thickest]
    profiles *= scale[:, None, None]
    profiles[:, 0] += .5 * tail * x
    profiles[:, 1] -= .5 * tail * x
    shapes = profiles.astype(np.float32)
    if not np.isfinite(shapes).all() or np.min(shapes[:, 0] - shapes[:, 1]) < -1e-5:
        raise ValueError("SuperWing CST sections have invalid surface ordering")
    return shapes


def source_data(folder):
    provenance = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for name in ("configs.dat", "index.npy", "training_samples_index.txt"):
        if sha256(folder / name) != provenance["assets"][name]["sha256"]:
            raise ValueError(f"Invalid SuperWing asset checksum for {name}")
    config_path = folder / "configs.dat"
    with config_path.open(encoding="utf-8") as header:
        fields = header.readline().split()[2:]
    if (len(fields) != 54 or fields[17:37] != [f"U{i}" for i in range(10)] * 2
            or fields[37] != "tcroot" or fields[:7] != ["SA", "DA", "DA_kink", "AR", "TR", "kink", "rootadj"]):
        raise ValueError("Unexpected SuperWing configuration header")
    configs = np.loadtxt(config_path, skiprows=1)
    data = np.load(folder / "index.npy", allow_pickle=False)
    if configs.shape != (4239, 55) or data.shape != (28856, 12):
        raise ValueError("Unexpected SuperWing source dimensions")
    if not np.isfinite(data).all() or not np.isfinite(configs).all():
        raise ValueError("Nonfinite SuperWing inputs or labels")
    if len(np.unique(data[:, :2], axis=0)) != len(data) or len(np.unique(configs[:, 0])) != len(configs):
        raise ValueError("Duplicate SuperWing case or geometry ID")
    groups = data[:, 0].astype(np.int64)
    if not np.array_equal(groups, data[:, 0]) or not np.array_equal(configs[:, 0], configs[:, 0].astype(np.int64)):
        raise ValueError("Noninteger SuperWing geometry IDs")
    case_rows = groups
    condition_ids = data[:, 1].astype(np.int64)
    if (groups.min() < 0 or groups.max() >= len(configs) or condition_ids.min() < 0
            or condition_ids.max() > 7 or not np.array_equal(condition_ids, data[:, 1])
            or not np.array_equal(data[:, 3], configs[case_rows, 39 + condition_ids])
            or not np.array_equal(data[:, 2], configs[case_rows, 47 + condition_ids])):
        raise ValueError("SuperWing flight conditions do not confirm the compact geometry row mapping")
    selected = np.loadtxt(folder / "training_samples_index.txt", dtype=np.int64).ravel()
    if len(selected) != 25985 or selected.min() < 0 or selected.max() >= len(data) or len(np.unique(selected)) != len(selected):
        raise ValueError("Invalid official SuperWing training split")
    train_groups = np.unique(groups[selected])
    tests = np.setdiff1d(np.arange(len(data)), selected)
    if len(tests) != 2871 or np.intersect1d(groups[tests], train_groups).size:
        raise ValueError("SuperWing official test geometries intersect the training split")
    inner_validation = np.random.default_rng(SEED).permutation(train_groups)[:382]
    is_validation = np.isin(groups[selected], inner_validation)
    splits = dict(train=selected[~is_validation], validation=selected[is_validation], test=tests)
    names = ["alpha_deg", "mach", "half_area", "half_span", *fields[:17], "tcroot"]
    geometry_inputs = configs[case_rows][:, [*range(1, 18), 38]]
    conditions = np.column_stack((data[:, 2:6], geometry_inputs)).astype(np.float32)
    shapes = section_profiles(configs[:, 18:38], configs[:, 38])
    targets = data[:, 9:12].astype(np.float32)
    if np.any(targets[:, 1] <= 0):
        raise ValueError("Nonpositive total drag cannot be transformed")
    return shapes, case_rows, conditions, targets, groups, names, splits, provenance


def score(actual, predicted):
    residual = predicted - actual
    return {name: {"mae": float(np.abs(residual[:, i]).mean()),
                   "rmse": float(np.sqrt(np.square(residual[:, i]).mean()))}
            for i, name in enumerate(TARGETS)}


def fit(profile, case_rows, scaled_c, scaled_y, y_mean, y_scale, splits, weight_path, args):
    torch.manual_seed(SEED)
    device = profile.device
    model = PointNet(scaled_c.shape[1], len(TARGETS)).to(device)
    if weight_path is not None:
        previous = torch.load(weight_path, weights_only=True, map_location=device)["forward"]
        current = model.state_dict()
        encoder = {name: state for name, state in previous.items() if name.startswith(("point_layers.", "shape_layers."))}
        if not encoder or any(name not in current or current[name].shape != state.shape for name, state in encoder.items()):
            raise ValueError("A-71 checkpoint encoder is incompatible with the SuperWing shape grid")
        model.load_state_dict({**current, **encoder})
    fit_rng = torch.Generator(device=device).manual_seed(SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=1e-4)
    loss_weights = torch.tensor([1., 2., 1.], device=device)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00012)
    batch_size = args.batch_size
    validation = splits["validation"]
    train = splits["train"]
    best, best_epoch, state = float("inf"), 0, None
    history = []
    start = time.perf_counter()

    def prediction(rows):
        return model(profile[case_rows[rows]], scaled_c[rows])

    def physical(values):
        result = values.detach().cpu().numpy() * y_scale + y_mean
        result[:, 1] = np.exp(result[:, 1])
        return result

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train), generator=fit_rng, device=device)
        for ids in chunks(train[order], batch_size):
            optimizer.zero_grad(set_to_none=True)
            residual = nn.functional.smooth_l1_loss(prediction(ids), scaled_y[ids], reduction="none")
            loss = (residual * loss_weights).mean()
            loss.backward()
            optimizer.step()
        schedule.step()
        model.eval()
        with torch.inference_mode():
            validation_error = torch.cat([
                prediction(ids) - scaled_y[ids] for ids in chunks(validation, batch_size)
            ]).abs().mean(0).cpu().numpy()
        metric = float(validation_error[[0, 1, 1, 2]].mean())
        history.append(metric)
        if metric < best:
            state = copy_weights(model)
            best_epoch, best = epoch, metric
        if epoch == 1 or epoch % 10 == 0:
            variant = "A71 transfer" if weight_path else "new initialization"
            print(f"SuperWing {variant} epoch {epoch}/{args.epochs}: validation {metric:.6f}", flush=True)
        if epoch - best_epoch >= 20:
            break
    elapsed = time.perf_counter() - start
    if state is None:
        raise RuntimeError("Training found no finite validation checkpoint")
    model.load_state_dict(state)
    with torch.inference_mode():
        predicted = physical(torch.cat([prediction(rows) for rows in chunks(splits["test"], batch_size)]))
    return state, predicted, {"validation_score": best, "best_epoch": best_epoch,
                              "epochs_completed": len(history), "fit_seconds": elapsed, "validation_history": history}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)
    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("Epochs and batch size must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    shapes, case_rows, conditions, actual, groups, names, splits, provenance = source_data(args.sources)
    scaled_c, c_mean, c_scale = normalized(conditions, splits["train"])
    transformed = actual.copy()
    transformed[:, 1] = np.log(transformed[:, 1])
    scaled_y, y_mean, y_scale = normalized(transformed, splits["train"])
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    tensors = [torch.as_tensor(value, device=device) for value in (shapes, case_rows, scaled_c, scaled_y)]
    torch_splits = {name: torch.as_tensor(values, device=device) for name, values in splits.items()}
    records, predictions = {}, {}
    for label, initial in (("a71_transfer", args.initial), ("scratch_control", None)):
        weights, predicted, report = fit(*tensors, y_mean, y_scale, torch_splits, initial, args)
        path = args.output / f"{label}.pt"
        save_weights(path, weights)
        metrics = score(actual[splits["test"]], predicted)
        records[label] = {**report, "test": metrics, "test_total_drag_counts_mae": 10_000 * metrics[TARGETS[1]]["mae"],
                          "checkpoint": path.name, "checkpoint_sha256": sha256(path)}
        predictions[label] = predicted
        print(f"{label} official test drag MAE {records[label]['test_total_drag_counts_mae']:.4f} counts", flush=True)
    selected = min(records, key=lambda name: records[name]["validation_score"])
    np.savez_compressed(args.output / "official-test.npz", source_rows=splits["test"], actual=actual[splits["test"]], **predictions)
    write_json(args.output / "report.json", {
        "format": "pavana-superwing-1", "study": EXTERNAL_PAPER, "sources": provenance,
        "initial_encoder_sha256": sha256(args.initial), "compute": str(device), "seed": SEED,
        "condition_names": names, "output_names": TARGETS,
        "condition_mean": c_mean.tolist(), "condition_scale": c_scale.tolist(),
        "output_mean_with_log_cd": y_mean.tolist(), "output_scale_with_log_cd": y_scale.tolist(),
        "splits": {name: {"rows": len(indices), "geometries": len(np.unique(groups[indices]))}
                   for name, indices in splits.items()},
        "rank_selection": "Inner geometry-disjoint validation only",
        "selected": selected, "metrics": records, "paper_drag_mae_counts_approx": 2.5,
        "paper_comparison_scope": "Scalar wing coefficient head; full-field model comparison requires surface-field targets",
        "a71_induced_drag_and_mission_benchmarks_updated": False,
        "test_predictions_sha256": sha256(args.output / "official-test.npz"),
    })


if __name__ == "__main__":
    main()
