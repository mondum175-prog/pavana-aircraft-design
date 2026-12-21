"""Evaluate a Gaussian airfoil surrogate on PAVANA's frozen fivefold protocol."""

import argparse
from hashlib import sha256 as hash_bytes
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

from ps.core import ROOT, digest, read, save
from .airfoil_comparators import compare_goals
from .airfoil_fivefold import archive_nominations, normalizers, partitions, score_nominations
from .airfoil_tandem import Dataset, Inverse, PointNet, ShapeBasis, ValidationBatches, aero_errors, chunks, optimize, save_weights
from .gs_ed import GaussianSurrogate, INFERENCE_SAMPLES, KL_WEIGHT, TRAIN_SAMPLES


WORK = ROOT.parents[1] / "work/airfoil_tandem"
BASELINES = ROOT / "artifacts/airfoil_fivefold"
CHECKPOINT_ARCHIVE = Path("D:/PAVANA-Archive/training/2026-12-06/historical-tandem-fivefold.zip")
ARCHIVE_SHA256 = "776f0fa840e56f7e742f1bd0aa8686bf69222f2b490f005881ef43e94ad3e9f5"
OUTPUT = Path("D:/PAVANA-Archive/Research/GS-ED-fivefold-matched-20261206")
SUMMARY = ROOT / "artifacts/airfoil_fivefold/gs-ed"
SOURCES = {
    "vspaero-native": ("vspaero_native/thin_camber/dataset.npz", "vspaero_native/thin_camber/manifest.json"),
    "transonic-vtdd": ("transonic/superfoil.npz", "transonic/manifest.json"),
    "transonic-fixed-lift": ("transonic_fixed_lift/superfoil_ft.npz", "transonic_fixed_lift/manifest.json"),
    "subsonic-ham2d": ("subsonic/ham2d_transition.npz", "subsonic/ham2d_transition.manifest.json"),
}


def existing_model(folder, historic, device):
    path = folder / "checkpoint/model.pt"
    if path.is_file():
        raw = path.read_bytes()
    else:
        if digest(CHECKPOINT_ARCHIVE) != ARCHIVE_SHA256:
            raise ValueError("Historical checkpoint archive differs from its verified receipt")
        with ZipFile(CHECKPOINT_ARCHIVE) as archive:
            raw = archive.read(path.relative_to(ROOT.parents[1]).as_posix())
    if hash_bytes(raw).hexdigest() != historic["checkpoint_sha256"]:
        raise ValueError("Historical model does not match its fold result")
    return torch.load(BytesIO(raw), map_location=device, weights_only=True)


def batches(rows, batch_size, seed, device):
    generator = torch.Generator(device=device).manual_seed(seed)

    def each_epoch():
        order = torch.randperm(len(rows), generator=generator, device=device)
        return chunks(rows[order], batch_size)

    return each_epoch


def fit_forward(model, profiles, conditions, labels, indices, valid, epochs, batch_size, seed):
    def loss(rows):
        x, c, y = profiles[rows], conditions[rows], labels[rows]
        if model.training:
            return model.training_loss(x, c, y)
        return F.mse_loss(model(x, c), y)

    started = perf_counter()
    optimize(model, batches(indices, batch_size, seed, profiles.device),
             ValidationBatches(valid, batch_size), loss, epochs, "GS-ED")
    return model.eval().requires_grad_(False), perf_counter() - started


def fit_inverse(inverse, basis, model, geometry, columns, targets, indices, valid, epochs, batch_size, seed):
    shape_targets = basis.encode(geometry)

    def loss(rows):
        c, y = columns[rows], targets[rows]
        proposal = inverse(y, c, basis.bounds)
        n = proposal.shape[1]
        estimates = model(basis(proposal.flatten(0, 1)), c.repeat_interleave(n, dim=0))
        error = F.smooth_l1_loss(estimates.reshape(len(rows), n, -1), y[:, None].expand(-1, n, -1),
                                 reduction="none").mean(dim=2)
        shape_error = (proposal - shape_targets[rows, None]).square().mean(dim=2)
        return (error.min(dim=1).values + .25 * error.mean(dim=1) + .03 * shape_error.min(dim=1).values).mean()

    started = perf_counter()
    optimize(inverse, batches(indices, batch_size, seed + 1, geometry.device),
             ValidationBatches(valid, batch_size), loss, epochs, "GS-ED tandem inverse")
    return inverse.eval(), perf_counter() - started


@torch.inference_mode()
def predictions(model, geometry, conditions, rows, batch_size):
    if isinstance(model, GaussianSurrogate):
        output = [model.distribution(geometry[i], conditions[i]) for i in chunks(rows, batch_size)]
        mean, scale = (torch.cat(items) for items in zip(*output, strict=True))
        return mean, scale.clamp_min(1e-6)
    mean = torch.cat([model(geometry[i], conditions[i]) for i in chunks(rows, batch_size)])
    return mean, torch.ones_like(mean)


def compare_forward(model, geometry, columns, labels, valid, test, physical, raw, names, batch_size):
    center, scale = predictions(model, geometry, columns, valid, batch_size)
    calibrated = ((center - labels[valid]).abs() / scale).cpu().numpy()
    prediction, spread = predictions(model, geometry, columns, test, batch_size)
    standardized = ((prediction - labels[test]).abs() / spread).cpu().numpy()
    levels = np.arange(1, 10) / 10
    factors = np.quantile(calibrated, levels, axis=0, method="higher")
    coverage = (standardized[None] <= factors[:, None]).mean(axis=1)
    interval = torch.as_tensor(factors[-1], device=spread.device, dtype=spread.dtype) * spread
    result = {"test_errors": aero_errors(physical(prediction) - raw, names),
              "standardized_test_rmse": float((prediction - labels[test]).square().mean().sqrt()),
              "coverage_90": dict(zip(names, coverage[-1].tolist(), strict=True)),
              "coverage_ece": dict(zip(names, np.abs(coverage - levels[:, None]).mean(axis=0).tolist(), strict=True)),
              "interval_90_mean_width": dict(zip(names, (physical(prediction + interval)
                      - physical(prediction - interval)).mean(axis=0).tolist(), strict=True))}
    risk_scale = torch.as_tensor(np.quantile(calibrated, .6827, axis=0), dtype=spread.dtype, device=spread.device)
    return result, risk_scale


def paired(a, b):
    joint = [(x, y) for x, y in zip(a, b, strict=True) if x is not None and y is not None]
    if not joint:
        return {"paired": 0, "historical_mean": None, "gs_ed_mean": None, "gs_ed_wins": 0, "historical_wins": 0}
    x, y = np.asarray(joint).T
    return {"paired": len(x), "historical_mean": float(x.mean()), "gs_ed_mean": float(y.mean()),
            "gs_ed_wins": int((y < x - 1e-8).sum()), "historical_wins": int((x < y - 1e-8).sum())}


def fold_run(data, split, historical_dir, protocol, args, out, seed):
    device = torch.device(args.device)
    historic = read(historical_dir / "comparison.json")
    meta = read(historical_dir / "checkpoint/model.json")
    old_split = read(historical_dir / "checkpoint/splits.json")
    for key, indices in split.items():
        if set(old_split[key]["groups"]) != set(data.groups[indices]):
            raise ValueError("Split changed from the archived geometry membership")
    if any(meta[k] != protocol[k] for k in ("dataset_sha256", "dataset_manifest_sha256")):
        raise ValueError("The fold checkpoint is for a different source archive")
    state = existing_model(historical_dir, historic, device)
    condition_fn, outcome_fn, physical = normalizers(meta, device)
    columns, labels = condition_fn(data.conditions), outcome_fn(data.outputs)
    geometry = torch.as_tensor(data.shapes[data.geometry_index], device=device)
    indices, valid, test = [torch.as_tensor(split[k], device=device) for k in ("train", "validation", "test")]
    counts = len(data.condition_names), len(data.output_names)
    pointnet = PointNet(*counts).to(device).eval()
    pointnet.load_state_dict(state["forward"])
    torch.manual_seed(seed)
    gs, forward_seconds = fit_forward(GaussianSurrogate(*counts).to(device), geometry, columns, labels,
                                      indices, valid, protocol["forward_epochs"], protocol["batch_size"], seed)
    reference_metrics, _ = compare_forward(pointnet, geometry, columns, labels, valid, test, physical,
                                            data.outputs[split["test"]], data.output_names, 512)
    gs_metrics, risk = compare_forward(gs, geometry, columns, labels, valid, test, physical,
                                        data.outputs[split["test"]], data.output_names, 512)
    basis = ShapeBasis.from_weights(state["basis"]).to(device)
    inverse = Inverse(*counts, meta["modes"]).to(device)
    inverse.load_state_dict(state["inverse_supervised"])
    inverse, inverse_seconds = fit_inverse(inverse, basis, gs, geometry, columns, labels, indices, valid,
                                            protocol["inverse_epochs"],
                                            protocol["batch_size"], seed)
    targets = historic["targets"]
    goals = np.asarray([row["target"]["row"] - 1 for row in targets])
    starting_rows = np.asarray([row["cma_training_seed_row"] - 1 for row in targets])
    if not np.isin(goals, split["test"]).all() or not np.isin(starting_rows, split["train"]).all():
        raise ValueError("Historical search geometry roles changed")
    starting = basis.encode(geometry[starting_rows])
    tolerance = 1e-6 * np.asarray(meta["output_scale"])
    bounds = (outcome_fn(np.asarray(meta["output_min"]) - tolerance),
              outcome_fn(np.asarray(meta["output_max"]) + tolerance))
    result = {"fold": historic["fold"], "test_cases": len(test), "goals": len(goals), "forward": {"pointnet": reference_metrics,
                "gs_ed": gs_metrics}, "forward_fit_seconds": forward_seconds, "inverse_fit_seconds": inverse_seconds,
              "validation_scale": risk.cpu().tolist(), "reference_checkpoint_sha256": historic["checkpoint_sha256"],
              "search": {}, "method_scores": {}}
    for method in ("tandem", "cma6", "cma30"):
        result["method_scores"][f"pointnet_{method}"] = [None if row["methods"][method]["archive"] is None else
                                                          row["methods"][method]["archive"]["score"] for row in targets]
    for mode, scale in (("mean", None), ("risk", risk)):
        replay = compare_goals(gs, inverse, basis, state["shape_reference"], starting, columns[goals], labels[goals],
                               meta["shape_support_distance"], protocol["seed"] + 100 * historic["fold"],
                               batch_size=protocol["batch_size"], response_bounds=bounds, uncertainty_scale=scale)
        for method, outcome in replay.items():
            choices = archive_nominations(data, goals, split["test"], outcome["shapes"].cpu().numpy(), outcome["valid"].cpu().numpy())
            observations = score_nominations(data, goals, choices, labels)
            key = f"gs_ed_{mode}_{method}"
            scores = [obs["score"] if obs is not None else None for obs in observations]
            result["method_scores"][key] = scores
            result["search"][key] = {"candidate_evaluations_per_goal": outcome["calls"],
                                     "decoded_samples_per_candidate": INFERENCE_SAMPLES,
                                     "archive_comparison": paired(result["method_scores"][f"pointnet_{method}"], scores),
                                     "archive_nominations": observations}
    out.mkdir(parents=True, exist_ok=True)
    save_weights(out / "model.pt", {"gs_ed": gs.cpu().state_dict(), "inverse": inverse.cpu().state_dict(),
                                    "basis": basis.cpu().state_dict(), "normalization": meta, "risk_scale": risk.cpu()})
    save(out / "comparison.json", result)
    return result


def summarize(folds, names):
    fold_weights = np.array([fold["test_cases"] for fold in folds])
    expected = {}
    for kind in ("pointnet", "gs_ed"):
        expected[kind] = {name: float(np.average([f["forward"][kind]["test_errors"][name]["mae"] for f in folds],
                                                  weights=fold_weights)) for name in names}
    scores = {key: [x for fold in folds for x in fold["method_scores"][key]] for key in folds[0]["method_scores"]}
    comparisons = {key: paired(scores[f"pointnet_{key.rsplit('_', 1)[-1]}"], values)
                   for key, values in scores.items() if key.startswith("gs_ed_")}
    for method in ("tandem", "cma6", "cma30"):
        comparisons[f"risk_vs_mean_{method}"] = paired(scores[f"gs_ed_mean_{method}"], scores[f"gs_ed_risk_{method}"])
    return {"pooled_forward_mae": expected, "paired_archive": comparisons,
            "forward_rows": int(fold_weights.sum()), "search_goals": sum(fold["goals"] for fold in folds),
            "folds": [{k: fold[k] for k in ("fold", "test_cases", "goals", "forward", "search")} for fold in folds]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args(argv)
    summary_path = args.summary or (SUMMARY if args.output.resolve() == OUTPUT.resolve() else args.output / "reports")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    for name in args.datasets:
        paths = [WORK / relative for relative in SOURCES[name]]
        original = BASELINES / name
        protocol = read(original / "protocol.json")
        if [digest(path) for path in paths] != [protocol[k] for k in ("dataset_sha256", "dataset_manifest_sha256")]:
            raise ValueError(f"{name} differs from the fivefold source archive")
        data = Dataset.load(paths[0])
        folds = []
        for index, split in enumerate(partitions(data.groups, protocol["seed"]), 1):
            folder = args.output / name / f"fold-{index}"
            if (folder / "comparison.json").exists():
                raise ValueError(f"Choose a fresh output location for {name}, fold {index}")
            folds.append(fold_run(data, split, original / f"fold-{index}", protocol, args, folder, protocol["seed"]))
            print(f"{name} {index}/5 complete", flush=True)
        report = summarize(folds, data.output_names)
        save(summary_path / f"{name}.json", {"dataset": name, "dataset_sha256": protocol["dataset_sha256"],
             "source": "https://arxiv.org/html/2601.21956v1", "train_latent_samples": TRAIN_SAMPLES,
             "inference_latent_samples": INFERENCE_SAMPLES, "kl_weight": KL_WEIGHT,
             "scope": "Geometry-only GS-ED inspired model. Shared inputs, fixed historic goals and inner validation calibration.",
             "evidence": "Archived solver labels for geometry-only nearest nominations at exact conditions. No new solver evaluations.",
             "forward_epochs": protocol["forward_epochs"], "native_solver_calls": 0, **report})


if __name__ == "__main__":
    main()
