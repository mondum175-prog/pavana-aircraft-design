"""Fit and evaluate 3D wing inverse design on one aerodynamic solver convention."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .airfoil_tandem import (
    ValidationBatches, aero_errors, chunks, conditions_only_ridge, copy_weights,
    normalized, optimize, save_weights, sha256, write_json,
)
from .wing_tandem import (
    WingPointNet, WingShapeBasis, WingTandemInverse, freeze_forward,
    frozen_forward_predictions, inverse_objective,
)


FORMAT = "pavana-3d-wing-tandem-v1"
SPLIT_NAMES = ("train", "validation", "test")
ENCODER_PREFIXES = ("point_layers.", "shape_layers.")


def matched_lift_contract(conditions, condition_names, targets, target_names):
    """Move solved angle of attack into the labels for queries at requested lift."""
    if "target_cl" not in condition_names or "alpha_deg" not in condition_names or "alpha_deg" in target_names:
        raise ValueError("Matched-lift archives need a lift request and a distinct solved angle")
    angle = condition_names.index("alpha_deg")
    return (np.delete(conditions, angle, axis=1), condition_names[:angle] + condition_names[angle + 1:],
            np.column_stack((targets, conditions[:, angle])), target_names + ("alpha_deg",))


@dataclass
class WingCases:
    geometry: np.ndarray
    groups: np.ndarray
    case_geometry: np.ndarray
    conditions: np.ndarray
    condition_names: tuple[str, ...]
    targets: np.ndarray
    target_names: tuple[str, ...]
    case_ids: np.ndarray
    splits: dict[str, np.ndarray]

    @classmethod
    def load(cls, path, seed, pressure=False, matched_lift=False):
        with np.load(path, allow_pickle=False) as source:
            geometry = source["geometry"].astype(np.float32)
            groups = source["groups"].astype(str)
            cases = source["case_geometry"]
            conditions = source["conditions"].astype(np.float32)
            targets = source["targets"].astype(np.float32)
            condition_names = tuple(source["condition_names"].astype(str))
            target_names = tuple(source["target_names"].astype(str))
            case_ids = (
                source["case_ids"].astype(str) if "case_ids" in source
                else np.arange(len(cases)).astype(str)
            )
            has_split = [name in source for name in SPLIT_NAMES]
            if any(has_split) and not all(has_split):
                raise ValueError("Provide all three archive split arrays or omit all three")
            splits = {name: source[name] for name in SPLIT_NAMES} if all(has_split) else None
            if pressure:
                cp = source["surface_cp"]
                if cp.shape != (len(cases), *geometry.shape[1:4]):
                    raise ValueError("Pressure labels must align exactly to the sampled surface grid")
                pressure_sites = (1, 4, 7)
                chord_sites = (4, 10, 18, 26)
                values = cp[:, pressure_sites][:, :, :, chord_sites].reshape(len(cases), -1)
                targets = np.column_stack((targets, values)).astype(np.float32)
                target_names += tuple(
                    f"cp_s{s}_{side}_c{x}"
                    for s in pressure_sites for side in ("upper", "lower") for x in chord_sites
                )

        if matched_lift:
            conditions, condition_names, targets, target_names = matched_lift_contract(
                conditions, condition_names, targets, target_names,
            )
        if geometry.ndim != 5 or geometry.shape[1:] != (9, 2, 33, 3):
            raise ValueError("geometry must use [wing, 9 span stations, 2 surfaces, 33 chord points, XYZ]")
        if groups.shape != (len(geometry),) or np.any(groups == ""):
            raise ValueError("Every geometry requires a stable split group")
        if (cases.ndim != 1 or cases.dtype.kind not in "ui" or not len(cases)
                or np.any(cases < 0) or np.any(cases >= len(geometry))):
            raise ValueError("case_geometry must contain valid row indices")
        if (conditions.shape != (len(cases), len(condition_names))
                or targets.shape != (len(cases), len(target_names))
                or not condition_names or not target_names
                or len(set(condition_names)) != len(condition_names)
                or len(set(target_names)) != len(target_names)):
            raise ValueError("Condition and target names must match their data columns")
        if case_ids.shape != (len(cases),) or len(np.unique(case_ids)) != len(cases):
            raise ValueError("Case identifiers must be unique")
        if not all(np.isfinite(values).all() for values in (geometry, conditions, targets)):
            raise ValueError("Training archive contains nonfinite values")
        if np.any(np.ptp(geometry[..., 1], axis=(1, 2, 3)) <= 0):
            raise ValueError("Every case must contain a true spanwise 3D wing surface")
        case_groups = groups[cases]
        if splits is None:
            ordered = np.random.default_rng(seed).permutation(np.unique(case_groups))
            if len(ordered) < 5:
                raise ValueError("At least five geometry groups are needed")
            size = max(1, round(.15 * len(ordered)))
            group_sets = np.split(ordered, [len(ordered) - 2 * size, len(ordered) - size])
            splits = {
                name: np.flatnonzero(np.isin(case_groups, group_ids))
                for name, group_ids in zip(SPLIT_NAMES, group_sets, strict=True)
            }
        indices = []
        seen, seen_shapes = set(), set()
        for name, rows in splits.items():
            if rows.ndim != 1 or rows.dtype.kind not in "ui" or not len(rows):
                raise ValueError(f"{name} requires a nonempty vector of integer case indices")
            if np.any(rows < 0) or np.any(rows >= len(cases)):
                raise ValueError(f"{name} contains out-of-range case indices")
            group_ids = set(case_groups[rows])
            if seen.intersection(group_ids):
                raise ValueError(f"Geometry groups leak into {name}")
            seen.update(group_ids)
            shape_ids = {
                hashlib.sha256(geometry[index].tobytes()).digest()
                for index in np.unique(cases[rows])
            }
            if seen_shapes.intersection(shape_ids):
                raise ValueError(f"Identical point clouds leak into {name}")
            seen_shapes.update(shape_ids)
            indices.append(rows)
        if not np.array_equal(np.sort(np.concatenate(indices)), np.arange(len(cases))):
            raise ValueError("The split must assign each case exactly once")
        return cls(geometry, groups, cases, conditions, condition_names, targets, target_names, case_ids, splits)


def normalization(data):
    fitting = data.splits["train"]
    training_geometry = np.unique(data.case_geometry[fitting])
    # Translate each wing by the root leading edge. Keep dimensional aspect
    # ratios by scaling all three axes by one train-only semi-span.
    root = data.geometry[:, :1, :, :1].mean(2, keepdims=True)
    scale = float(np.median(np.ptp(data.geometry[training_geometry, ..., 1], axis=(1, 2, 3))))
    geometry = (data.geometry - root) / scale
    conditions, c_mean, c_scale = normalized(data.conditions, fitting)
    targets, y_mean, y_scale = normalized(data.targets, fitting)
    return geometry, conditions, targets, root, scale, (c_mean, c_scale, y_mean, y_scale)


def scaled_error(predicted, observed, weights):
    return ((predicted - observed).square() * weights).mean(dim=-1)


def best_proposals(forward, basis, proposals, conditions, targets, template, weights):
    predicted = frozen_forward_predictions(forward, basis, proposals, conditions, template)
    error = scaled_error(predicted, targets[:, None], weights)
    fold = torch.arange(len(error), device=error.device)
    best = error.argmin(dim=1)
    return proposals[fold, best], predicted[fold, best]


def refine_proposals(forward, basis, proposals, conditions, targets, template, weights, steps):
    """Sung-style projected Adam on geometry codes, using the same forward evaluator."""
    with torch.enable_grad():
        guesses = nn.Parameter(proposals.detach().clone())
        optimizer = torch.optim.Adam([guesses], lr=.035)
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            predicted = frozen_forward_predictions(forward, basis, guesses, conditions, template)
            loss = scaled_error(predicted, targets[:, None], weights).mean()
            (loss + .015 * (guesses - proposals).square().mean()).backward()
            optimizer.step()
            with torch.no_grad():
                guesses.clamp_(-basis.bounds, basis.bounds)
    return guesses.detach()


def initialize_encoder(model, transfer_path):
    weights = torch.load(transfer_path, weights_only=True, map_location="cpu")
    source = weights["forward"]
    target = model.state_dict()
    encoder = {key: value for key, value in source.items() if key.startswith(ENCODER_PREFIXES)}
    expected = {key for key in target if key.startswith(ENCODER_PREFIXES)}
    if set(encoder) != expected or not expected:
        raise ValueError("External checkpoint uses an incompatible 3D PointNet encoder")
    model.load_state_dict({**target, **encoder})


def train(data, args):
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    arrays = normalization(data)
    geometry_np, c_np, y_np, root, scale, norm = arrays
    c_mean, c_scale, y_mean, y_scale = norm
    tensor = lambda values: torch.as_tensor(values, device=device)
    geometry, conditions, targets = map(tensor, (geometry_np, c_np, y_np))
    cases = tensor(data.case_geometry.astype(np.int64))
    folds = {key: tensor(value.astype(np.int64)) for key, value in data.splits.items()}
    fitting, validation, test = (folds[name] for name in SPLIT_NAMES)
    train_geo = np.unique(data.case_geometry[data.splits["train"]])
    rng = torch.Generator(device=device).manual_seed(args.seed)

    def batches():
        rows = fitting[torch.randperm(len(fitting), generator=rng, device=device)]
        return chunks(rows, args.batch_size)

    val_batches = ValidationBatches(validation, args.batch_size)

    def physical(predicted):
        return predicted.detach().cpu().numpy() * y_scale + y_mean

    pressure_cols = np.array([label.startswith("cp_s") for label in data.target_names])
    weights_np = np.ones(len(data.target_names), dtype=np.float32)
    if pressure_cols.any():
        weights_np[pressure_cols] = np.count_nonzero(~pressure_cols) / np.count_nonzero(pressure_cols)
    weights = tensor(weights_np)

    def score_for(model, rows):
        with torch.no_grad():
            return torch.cat([model(geometry[cases[i]], conditions[i]) for i in chunks(rows, args.batch_size)])

    def eval_for(model, rows):
        return aero_errors(physical(score_for(model, rows)) - data.targets[rows.cpu().numpy()], data.target_names)

    history, forward_scores, forward_weights, validation_losses = {}, {}, {}, {}
    dimensions = (len(data.condition_names), len(data.target_names))
    initializations = [("scratch", None)]
    if args.encoder_from is not None:
        initializations.append(("external_encoder_transfer", args.encoder_from))
    for name, initial in initializations:
        torch.manual_seed(args.seed)
        rng.manual_seed(args.seed)
        model = WingPointNet(*dimensions).to(device)
        model.calibrate_geometry(geometry[tensor(train_geo)])
        if initial is not None:
            initialize_encoder(model, initial)

        def forward_loss(i):
            prediction = model(geometry[cases[i]], conditions[i])
            loss = nn.functional.smooth_l1_loss(prediction, targets[i], reduction="none")
            return (loss * weights).mean()

        history[name] = optimize(model, batches, val_batches, forward_loss, args.forward_epochs, name)
        validation_losses[name] = min(epoch["validation"] for epoch in history[name])
        forward_weights[name] = copy_weights(model)
        forward_scores[name] = {"validation": eval_for(model, validation), "test": eval_for(model, test)}

    selected = min(validation_losses, key=validation_losses.get)
    forward = freeze_forward(WingPointNet(*dimensions).to(device))
    forward.load_state_dict(forward_weights[selected])
    frozen = copy_weights(forward)
    forward_test = score_for(forward, test)

    report = {
        "format": FORMAT,
        "seed": args.seed,
        "device": str(device),
        "solver_scope": args.solver_scope,
        "matched_lift_angle_is_output": args.matched_lift,
        "input_file": str(args.data.resolve()),
        "input_sha256": sha256(args.data),
        "source_provenance": {
            "file": str(args.provenance.resolve()), "sha256": sha256(args.provenance)
        } if args.provenance else None,
        "external_encoder_sha256": sha256(args.encoder_from) if args.encoder_from else None,
        "condition_names": data.condition_names,
        "target_names": data.target_names,
        "case_counts": {
            name: {
                "rows": len(rows),
                "geometries": len(np.unique(data.case_geometry[rows])),
                "groups": len(np.unique(data.groups[data.case_geometry[rows]])),
            } for name, rows in data.splits.items()
        },
        "forward_selection": {"selected": selected, "validation_losses": validation_losses},
        "forward_metrics": forward_scores,
        "conditions_only_baseline": aero_errors(
            conditions_only_ridge(c_np, data.targets, data.splits["train"], data.splits["test"])
            - data.targets[data.splits["test"]], data.target_names,
        ),
        "inverse_template": "Known spanwise planform coordinates of the requested geometry, with z withheld.",
        "inverse_cfd_verified": False,
        "aircraft_benchmark_eligible": False,
    }
    weights_file = {
        "forward": frozen,
        "scalers": {key: torch.from_numpy(value) for key, value in zip(
            ("condition_mean", "condition_scale", "target_mean", "target_scale"), norm, strict=True)},
        "length_scale": scale,
    }
    arrays_to_store = {
        "case_ids": data.case_ids[data.splits["test"]],
        "groups": data.groups[data.case_geometry[data.splits["test"]]],
        "conditions": data.conditions[data.splits["test"]],
        "observed": data.targets[data.splits["test"]],
        "forward_prediction": physical(forward_test),
    }
    if args.forward_only:
        return report, history, weights_file, arrays_to_store

    basis = WingShapeBasis(geometry[tensor(train_geo)], modes=args.modes).to(device)
    shape_labels = basis.encode(geometry).detach()
    inverse = WingTandemInverse(*dimensions, basis.mode_count, heads=args.heads).to(device)

    def template(i):
        xy = geometry[cases[i], ..., :2]
        return torch.cat((xy, torch.zeros_like(xy[..., :1])), dim=-1)

    def supervised(i):
        codes = inverse(targets[i], conditions[i], basis.bounds)
        error = (codes - shape_labels[cases[i], None]).square().mean(-1)
        return (error.min(1).values + .05 * error.mean(1)).mean()

    history["inverse_supervised"] = optimize(
        inverse, batches, val_batches, supervised, args.inverse_epochs, "Inverse warm-up",
    )
    baseline = WingTandemInverse(*dimensions, basis.mode_count, heads=args.heads).to(device)
    baseline.load_state_dict(copy_weights(inverse))
    baseline.eval()

    def cycle(i):
        codes = inverse(targets[i], conditions[i], basis.bounds)
        predicted = frozen_forward_predictions(forward, basis, codes, conditions[i], template(i))
        return inverse_objective(predicted, targets[i], codes, shape_labels[cases[i]], target_weights=weights)

    history["inverse_tandem"] = optimize(
        inverse, batches, val_batches, cycle, args.inverse_epochs, "Frozen-forward tandem",
    )
    if any(not torch.equal(frozen[key], value) for key, value in copy_weights(forward).items()):
        raise RuntimeError("PointNet weights changed during tandem training")

    def reconstruct(rows, variant):
        wings = []
        for i in chunks(rows, args.batch_size):
            with torch.no_grad():
                mapper = inverse if variant == "tandem" else baseline
                codes = mapper(targets[i], conditions[i], basis.bounds)
                xy = template(i)
                if variant == "refined":
                    codes = refine_proposals(forward, basis, codes, conditions[i], targets[i],
                                             xy, weights, args.refine_steps)
                codes, _ = best_proposals(forward, basis, codes, conditions[i], targets[i], xy, weights)
                wings.append(basis.decode(codes, xy))
        return torch.cat(wings)

    train_codes = shape_labels[tensor(train_geo)]
    valid_codes = shape_labels[cases[validation]]
    valid_distance = torch.cat([torch.cdist(rows, train_codes).amin(dim=1) for rows in chunks(valid_codes, 64)])
    support_limit = float(torch.quantile(valid_distance, .95))
    report["inverse"] = {
        "latent_modes": basis.mode_count,
        "proposal_heads": args.heads,
        "refinement_steps": args.refine_steps,
        "reference_cases": len(fitting),
        "support_distance_limit": support_limit,
        "metrics_scope": "Target agreement uses frozen PointNet; observed held-out solver labels assess the forward lane.",
        "variants": {},
    }
    reference = data.targets[data.splits["test"]]
    test_case_geo = data.case_geometry[data.splits["test"]]
    for variant in ("supervised", "tandem", "refined"):
        wings = reconstruct(test, variant)
        source_wings = wings.cpu().numpy() * scale + root[test_case_geo]
        # Recompute both agreement and support on the surface that is actually saved.
        physical_wings = tensor(source_wings)
        restored = (physical_wings - physical_wings[:, :1, :, :1].mean(2, keepdim=True)) / scale
        with torch.no_grad():
            codes = basis.encode(restored)
            pred = torch.cat([
                forward(surface, c) for surface, c in zip(
                    chunks(restored, args.batch_size), chunks(conditions[test], args.batch_size), strict=True)
            ])
        distances = torch.cat([torch.cdist(rows, train_codes).amin(dim=1) for rows in chunks(codes, 64)])
        support = distances.cpu().numpy() <= support_limit
        geometry_error = (wings - geometry[cases[test]]).square().mean().sqrt().item() * scale
        response = physical(pred)
        report["inverse"]["variants"][variant] = {
            "pointnet_target_error": aero_errors(response - reference, data.target_names),
            "xyz_rmse_in_source_length_units": geometry_error,
            "within_validation_geometry_support": int(support.sum()),
        }
        arrays_to_store[f"{variant}_prediction"] = response
        arrays_to_store[f"{variant}_geometry"] = source_wings
        arrays_to_store[f"{variant}_in_support"] = support

    weights_file.update({
        "inverse": copy_weights(inverse),
        "inverse_supervised": copy_weights(baseline),
        "basis": copy_weights(basis),
        "heads": args.heads,
    })
    return report, history, weights_file, arrays_to_store


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--provenance", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--solver-scope", required=True)
    parser.add_argument("--encoder-from", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--forward-epochs", type=int, default=60)
    parser.add_argument("--inverse-epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--modes", type=int, default=24)
    parser.add_argument("--heads", type=int, default=3)
    parser.add_argument("--refine-steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7109)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--forward-only", action="store_true")
    parser.add_argument("--include-pressure", action="store_true")
    parser.add_argument("--matched-lift", action="store_true",
                        help="Use the requested CL as input and predict the solver's converged angle.")
    args = parser.parse_args(argv)
    if min(args.forward_epochs, args.inverse_epochs, args.batch_size, args.modes, args.heads,
           args.refine_steps, args.cpu_threads) < 1:
        parser.error("Training counts must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output is already populated. Choose a new directory for this experiment.")
    if args.provenance:
        supplied = json.loads(args.provenance.read_text(encoding="utf-8"))
        checksum = supplied.get("archive_sha256", supplied.get("artifact_sha256"))
        if checksum != sha256(args.data):
            parser.error("Source manifest does not match the training archive checksum")
    args.output.mkdir(parents=True, exist_ok=True)
    data = WingCases.load(args.data, args.seed, args.include_pressure, args.matched_lift)
    print(f"Loaded {len(data.geometry)} 3D wings and {len(data.case_ids)} aerodynamic cases", flush=True)
    report, history, weights, arrays = train(data, args)
    save_weights(args.output / "model.pt", weights)
    write_json(args.output / "history.json", history)
    np.savez_compressed(args.output / "heldout.npz", **arrays)
    report["checkpoint_sha256"] = sha256(args.output / "model.pt")
    report["predictions_sha256"] = sha256(args.output / "heldout.npz")
    write_json(args.output / "report.json", report)
    print(f"Saved 3D wing model and held-out results to {args.output}", flush=True)


if __name__ == "__main__":
    main()

