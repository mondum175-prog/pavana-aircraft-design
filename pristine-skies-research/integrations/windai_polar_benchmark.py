"""Compare scalar polar predictors on Wind AI Bench's held-out airfoils."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from ps.core import ROOT, digest, save
from .airfoil_data_subsonic import ALPHA, SOURCE_ETAG, sample_shape, shape_group
from .airfoil_tandem import PointNet, ValidationBatches, chunks, cosine_grid, normalized, optimize, save_weights
from .windai_turbulent_source import DESTINATION, GEOMETRY_SHA256, GROUP


OUTPUT = ROOT / "artifacts/airfoil_tandem/windai-paper-method"
COEFFICIENTS = ("cl", "cd", "cm")
BUDGETS = (5, 20, 55, 150)
TEST_IDS = np.arange(1770, 1830)
LOW_ANGLE = (ALPHA >= -4) & (ALPHA <= 6)
PAPER = "https://arxiv.org/html/2504.15993v2"
AUTHOR_CODE = "https://github.com/OllieS-PhD/Benchmark_Aerofoils/tree/522dca106c522824c5770f350d44912d9aaf2cb8"


def samples(path):
    with np.load(path, allow_pickle=False) as data:
        receipt = json.loads(data["receipt"].item())
        geometry, angles, polar = (data[key] for key in ("landmarks", "alpha", "polar"))
    if (receipt.get("source_group") != GROUP or receipt.get("etag") != SOURCE_ETAG
            or receipt.get("coordinates_sha256") != GEOMETRY_SHA256
            or geometry.shape != (1830, 1001, 2) or polar.shape != (1830, 25, 3)
            or not np.array_equal(angles, ALPHA)):
        raise ValueError("Expected the pinned fully turbulent Wind AI Bench source and angle schedule")
    grid = cosine_grid()
    profiles = np.zeros((len(geometry), 2, len(grid)), np.float32)
    groups = np.full(len(geometry), "", dtype="<U30")
    for index, outline in enumerate(geometry):
        profile, _ = sample_shape(outline, grid)
        if profile is not None:
            profiles[index] = profile
            groups[index] = shape_group(profile)
    complete = (groups != "") & np.isfinite(polar).all(axis=(1, 2)) & (polar[..., 1] > 0).all(axis=1)
    if not complete[TEST_IDS].all() or len(np.unique(groups[TEST_IDS])) != len(TEST_IDS):
        raise ValueError("The released 60-geometry test set is incomplete or has duplicate canonical shapes")
    eligible = np.flatnonzero(complete & (np.arange(len(geometry)) < TEST_IDS[0])
                              & ~np.isin(groups, groups[TEST_IDS]))
    _, first = np.unique(groups[eligible], return_index=True)
    return profiles, polar, eligible[np.sort(first)], receipt


class GeometryMlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * len(cosine_grid()) + 1, 128), nn.SiLU(),
                                 nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, len(COEFFICIENTS)))

    def forward(self, profile, angle):
        return self.net(torch.cat((10 * profile.flatten(1), angle), dim=1))


def metrics(prediction, truth):
    delta = prediction - truth
    result = {}
    for label, region in (("all_angles", slice(None)), ("minus4_to_plus6_deg", LOW_ANGLE)):
        error = delta[:, region]
        result[label] = {key: {"mae": float(np.mean(np.abs(error[..., i]))),
                               "rmse": float(np.sqrt(np.mean(error[..., i] ** 2))),
                               "bias": float(np.mean(error[..., i]))}
                         for i, key in enumerate(COEFFICIENTS)}
    return result


def neural_fit(model, profiles, labels, fit, validation, epochs, seed, device):
    torch.manual_seed(seed)
    net = model().to(device)
    log_labels = labels.copy()
    log_labels[..., 1] = np.log(log_labels[..., 1], where=log_labels[..., 1] > 0,
                               out=np.zeros_like(log_labels[..., 1]))
    scaled_y, mean, scale = normalized(log_labels.reshape(-1, 3), rows(fit))
    angles = np.tile(ALPHA, len(profiles)).reshape(-1, 1)
    scaled_angles, angle_mean, angle_scale = normalized(angles, rows(fit))
    shape, target, condition = (torch.as_tensor(part, device=device, dtype=torch.float32)
                                for part in (profiles, scaled_y, scaled_angles))
    train_i, val_i, test_i = (torch.as_tensor(rows(group), device=device) for group in (fit, validation, TEST_IDS))
    rng = torch.Generator(device=device).manual_seed(seed)

    def training_batches():
        return chunks(train_i[torch.randperm(len(train_i), generator=rng, device=device)], 256)

    def forward(index):
        return net(shape[index // len(ALPHA)], condition[index])

    def loss(index):
        return nn.functional.mse_loss(forward(index), target[index])

    before = perf_counter()
    history = optimize(net, training_batches, ValidationBatches(val_i, 256), loss, epochs, net.__class__.__name__)
    net.eval()
    with torch.inference_mode():
        def predict(index):
            values = torch.cat([forward(batch) for batch in chunks(index, 256)]).cpu().numpy()
            values = values.reshape(-1, len(ALPHA), 3) * scale + mean
            values[..., 1] = np.exp(values[..., 1])
            return values

        val_y, test_y = predict(val_i), predict(test_i)
    checkpoint = {"weights": net.cpu().state_dict(), "output_mean": torch.tensor(mean),
                  "output_scale": torch.tensor(scale), "angle_mean": torch.tensor(angle_mean),
                  "angle_scale": torch.tensor(angle_scale), "log_drag": True}
    return val_y, test_y, {"fit_seconds": perf_counter() - before, "epochs": len(history)}, checkpoint


def rows(indices):
    return (np.asarray(indices)[:, None] * len(ALPHA) + np.arange(len(ALPHA))).ravel()


def shape_kernel(profiles, labels, fit, validation):
    """Fit regularized polar interpolation on camber and thickness distributions."""
    before = perf_counter()
    features = np.concatenate((profiles.mean(axis=1)[:, 1::4], np.diff(profiles, axis=1)[:, 0, 1::4]), axis=1)
    train_x = features[fit]
    scale = np.maximum(train_x.std(axis=0), 1e-5)
    features = features / scale
    query_ids = np.r_[fit, validation, TEST_IDS]
    distances = ((features[query_ids, None] - features[fit][None, :]) ** 2).mean(axis=-1).astype(np.float64)
    raw = labels[fit].copy()
    raw[..., 1] = np.log(raw[..., 1])
    center = raw.mean(axis=0)
    residual = (raw - center).reshape(len(fit), -1)
    winner = None
    identity = np.eye(len(fit))
    for width in (.35, .7, 1.4, 2.8):
        kernel = np.exp(-distances / (2 * width**2))
        for ridge in (1e-5, .002, .02, .10):
            weights = np.linalg.solve(kernel[:len(fit)] + ridge * identity, residual)
            values = ((kernel[len(fit):] @ weights).reshape(-1, len(ALPHA), 3) + center)
            values[..., 1] = np.exp(values[..., 1])
            val_y, test_y = values[:len(validation)], values[len(validation):]
            error = drag_score(val_y, labels[validation])
            if winner is None or error < winner[0]:
                winner = (error, width, ridge, val_y, test_y, weights)
    _, width, ridge, val_y, test_y, weights = winner
    state = {"training_features": torch.tensor(features[fit]), "feature_scale": torch.tensor(scale),
             "coefficients": torch.tensor(weights), "center": torch.tensor(center), "length_scale": width,
             "log_drag": True}
    return val_y, test_y, {"fit_seconds": perf_counter() - before, "length_scale": width, "regularization": ridge}, state


def drag_score(predict, truth):
    return float(np.mean(np.abs(predict[:, LOW_ANGLE, 1] - truth[:, LOW_ANGLE, 1])))


def split(eligible, budget, seed):
    chosen = np.random.default_rng(seed).permutation(eligible)[:budget]
    fit_count = round(.7 * budget)
    if len(chosen) != budget or not 0 < fit_count < budget:
        raise ValueError("A budget must leave separate fitting and validation geometries")
    return chosen[:fit_count], chosen[fit_count:]


def run(args):
    profiles, labels, eligible, source = samples(args.data)
    output = args.output
    if (output / "scalar-report.json").exists():
        raise ValueError("Choose a new output directory to preserve the completed comparison")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    device = torch.device(args.device)
    report = {"format": "pavana-windai-polar-learning-curve-v1", "data_sha256": digest(args.data), "source": source,
              "paper": PAPER, "author_code": AUTHOR_CODE, "test_shape_ids": TEST_IDS.tolist(),
              "test_cases": int(len(TEST_IDS) * len(ALPHA)), "eligible_non_test_geometries": int(len(eligible)),
              "train_alphas_deg": ALPHA.tolist(), "inputs": "Only geometry and angle of attack at fixed Mach and Reynolds number",
              "scope": "Direct scalar CFD coefficient prediction. Paper predicts nodal flow and derives lift from vorticity.",
              "selection": "Minimum validation drag MAE from -4 to +6 degrees. Test labels score final predictions only.",
              "protocol_differences": ["Seeded 70/30 original-pool geometry split; published training IDs were not recorded.",
                                       "25 training angles as described in the paper; released training loop uses 24.",
                                       "Uses direct scalar targets; the paper uses five field targets and a separate force postprocessor."],
              "direct_paper_win": False, "native_solver_calls": 0, "epochs": args.epochs, "device": str(device), "runs": []}
    for seed in args.seeds:
        for budget in args.budgets:
            fit, validation = split(eligible, budget, seed)
            result = {"training_budget": budget, "seed": seed, "fit_shape_ids": fit.tolist(),
                      "validation_shape_ids": validation.tolist(), "models": {}}
            train_mean = np.broadcast_to(labels[fit].mean(axis=0), labels[TEST_IDS].shape)
            result["models"]["condition_only"] = {"test": metrics(train_mean, labels[TEST_IDS])}
            winners = {}
            for name, learner in (("mlp", GeometryMlp), ("pointnet", lambda: PointNet(1, 3)), ("shape_kernel", None)):
                if learner is None:
                    val_y, test_y, detail, checkpoint = shape_kernel(profiles, labels, fit, validation)
                else:
                    val_y, test_y, detail, checkpoint = neural_fit(learner, profiles, labels, fit, validation,
                                                                  args.epochs, seed, device)
                val_drag = drag_score(val_y, labels[validation])
                result["models"][name] = {**detail, "validation_drag_mae": val_drag,
                                             "test": metrics(test_y, labels[TEST_IDS])}
                winners[name] = (val_drag, checkpoint, test_y)
            chosen = min(winners, key=lambda name: winners[name][0])
            _, state, prediction = winners[chosen]
            prefix = f"budget-{budget:03d}-seed-{seed}"
            save_weights(output / f"{prefix}.pt", {**state, "model": chosen, "data_sha256": report["data_sha256"]})
            np.savez_compressed(output / f"{prefix}-heldout.npz", test_ids=TEST_IDS, alpha=ALPHA, prediction=prediction)
            result["validation_selected_model"] = chosen
            result["selected_checkpoint"] = f"{prefix}.pt"
            report["runs"].append(result)
            save(output / "scalar-progress.json", report)
            print(f"{prefix}: {chosen} validation winner; held-out low-angle drag MAE "
                  f"{1e4 * drag_score(prediction, labels[TEST_IDS]):.3f} counts", flush=True)
    save(output / "scalar-report.json", report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DESTINATION)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--budgets", type=int, nargs="+", choices=BUDGETS, default=list(BUDGETS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[71])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if args.epochs < 1 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds) or len(set(args.budgets)) != len(args.budgets):
        parser.error("Specify positive epochs, distinct budgets and distinct nonnegative seeds")
    run(args)


if __name__ == "__main__":
    main()
