"""Replay a trained 3D PointNet on a separate, coefficient-matched solver archive."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .airfoil_tandem import aero_errors, chunks, sha256, write_json
from .wing_tandem import WingPointNet, WingShapeBasis
from .wing_tandem_train import matched_lift_contract


def load_model(directory):
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    checkpoint = directory / "model.pt"
    if sha256(checkpoint) != report["checkpoint_sha256"]:
        raise ValueError("Model checkpoint checksum differs from the training report")
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    forward = WingPointNet(len(report["condition_names"]), len(report["target_names"]))
    forward.load_state_dict(state["forward"])
    return forward.eval(), state, report


def solve_angle(forward, cloud, conditions, scalers, angle_column, lift_column, targets, limits):
    """Solve requested lift within the observed alpha interval using PointNet."""
    low, high = (torch.full_like(targets, float(value)) for value in limits)

    def predict(angle):
        physical = conditions.clone()
        physical[:, angle_column] = angle
        inputs = (physical - scalers["condition_mean"]) / scalers["condition_scale"]
        return forward(cloud, inputs) * scalers["target_scale"] + scalers["target_mean"]

    lift_curve = torch.stack([predict(torch.lerp(low, high, t))[:, lift_column] for t in np.linspace(0, 1, 9)])
    selectable = ((lift_curve[0] <= targets) & (lift_curve[-1] >= targets)
                  & (lift_curve.diff(dim=0) > 0).all(dim=0))
    for _ in range(20):
        middle = (low + high) / 2
        below = predict(middle)[:, lift_column] < targets
        low = torch.where(below, middle, low)
        high = torch.where(below, high, middle)
    angle = (low + high) / 2
    return angle.numpy(), predict(angle).numpy(), selectable.numpy()


def replay(model_dir, cases_path, manifest_path, request_lift=False):
    torch.set_num_threads(2)
    forward, state, report = load_model(model_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checksum = sha256(cases_path)
    if manifest.get("archive_sha256") != checksum:
        raise ValueError("Fresh solver archive checksum differs from its manifest")
    if checksum == report["input_sha256"]:
        raise ValueError("Fresh replay cannot use the model's original training archive")
    with np.load(cases_path, allow_pickle=False) as data:
        raw_inputs, raw_outputs = tuple(data["condition_names"].astype(str)), tuple(data["target_names"].astype(str))
        inputs, outputs = raw_inputs, raw_outputs
        ids, groups = data["case_ids"].astype(str), data["groups"].astype(str)
        cloud = torch.as_tensor(data["geometry"], dtype=torch.float32)
        rows = torch.as_tensor(data["case_geometry"], dtype=torch.int64)
        observed = data["targets"].astype(np.float64)
        raw_conditions = data["conditions"].astype(np.float64)
    requested, observed_alpha = None, None
    if request_lift:
        if report.get("matched_lift_angle_is_output") or "target_cl" not in raw_inputs:
            raise ValueError("Lift solving needs a fixed-alpha model and a native target-lift archive")
        inputs = tuple(report["condition_names"])
        if "alpha_deg" not in inputs or "cl" not in outputs or "alpha_deg" not in raw_inputs:
            raise ValueError("Lift solving requires both angle and lift columns")
        requested = torch.as_tensor(raw_conditions[:, raw_inputs.index("target_cl")], dtype=torch.float32)
        observed_alpha = raw_conditions[:, raw_inputs.index("alpha_deg")].copy()
        raw_conditions = raw_conditions[:, [raw_inputs.index(name) for name in inputs]]
    elif report.get("matched_lift_angle_is_output"):
        raw_conditions, inputs, observed, outputs = matched_lift_contract(
            raw_conditions, raw_inputs, observed, raw_outputs,
        )
    if list(inputs) != report["condition_names"] or list(outputs) != report["target_names"]:
        raise ValueError("Solver input or output conventions differ from the trained model")
    conditions = torch.as_tensor(raw_conditions, dtype=torch.float32)

    source_provenance = report.get("source_provenance")
    if source_provenance is None:
        raise ValueError("Model has no archived solver provenance")
    train_manifest_path = Path(source_provenance["file"])
    if sha256(train_manifest_path) != source_provenance["sha256"]:
        raise ValueError("Original solver manifest changed since training")
    train_manifest = json.loads(train_manifest_path.read_text(encoding="utf-8"))
    for key in ("vspaero_sha256", "geometry_axes_units", "reference_si", "drag_quantity",
                "mesh_span_chord", "wake_nodes", "wake_iterations", "wake_relaxation", "fit_scope"):
        if key == "fit_scope" and request_lift:
            continue
        if key in train_manifest and train_manifest[key] != manifest.get(key):
            raise ValueError(f"Fresh archive differs in {key}")

    source = Path(report["input_file"])
    if sha256(source) != report["input_sha256"]:
        raise ValueError("Original training archive changed before replay")
    with np.load(source, allow_pickle=False) as prior:
        prior_groups = set(prior["groups"].astype(str))
        prior_xyz = prior["geometry"]
        prior_inputs = prior["condition_names"].tolist()
        prior_c = prior["conditions"].astype(np.float64)[:, [prior_inputs.index(name) for name in inputs]]
    independent = np.array([
        group not in prior_groups and not np.any(np.all(np.isclose(prior_xyz, surface, atol=1e-6, rtol=0),
                                                       axis=(1, 2, 3, 4)))
        for group, surface in zip(groups, cloud.numpy(), strict=True)
    ])[rows.numpy()]
    cloud = (cloud - cloud[:, :1, :, :1].mean(2, keepdims=True)) / state["length_scale"]
    c_scale = state["scalers"]["condition_scale"]
    continuous = np.ptp(prior_c, axis=0) > 1e-7 * np.maximum(np.abs(prior_c.mean(0)), 1)
    physical = conditions.numpy()
    tolerance = 2e-6 * np.maximum(np.abs(prior_c.mean(0)), 1)
    within_conditions = (
        (physical >= prior_c.min(0) - tolerance) & (physical <= prior_c.max(0) + tolerance)
    ).all(axis=1)
    # Small solver variability in a solved AoA still counts as extrapolation if
    # it exceeds the complete observed domain. Preserve the flag in the output.
    scaled = (conditions - state["scalers"]["condition_mean"]) / c_scale
    with torch.inference_mode():
        if request_lift:
            angle_column = inputs.index("alpha_deg")
            scale = state["scalers"]
            limits = prior_c[:, angle_column].min(), prior_c[:, angle_column].max()
            predicted_alpha, predicted, bracketed = solve_angle(
                forward, cloud[rows], conditions, scale, angle_column, outputs.index("cl"), requested, limits,
            )
        else:
            y = torch.cat([forward(cloud[rows[i]], scaled[i]) for i in chunks(torch.arange(len(rows)), 64)])
            predicted = (y * state["scalers"]["target_scale"] + state["scalers"]["target_mean"]).numpy()
            bracketed = np.ones(len(ids), dtype=bool)
        eligible = independent & within_conditions & bracketed
        output = {
            "source": str(cases_path.resolve()),
            "source_sha256": checksum,
            "prediction_checkpoint_sha256": report["checkpoint_sha256"],
            "solver_scope": report["solver_scope"],
            "coefficient_names": outputs,
            "condition_columns_varying": np.asarray(inputs)[continuous].tolist(),
            "cases": [
                {"case_id": identifier, "geometry_new": bool(new), "conditions_in_range": bool(covered),
                 "observed": expected.tolist(), "predicted": result.tolist() if solved else None}
                for identifier, new, covered, expected, result, solved in zip(
                    ids, independent, within_conditions, observed, predicted, bracketed, strict=True)
            ],
            "cases_with_new_geometry": int(independent.sum()),
            "eligible_new_cases": int(eligible.sum()),
            "errors_on_new_geometries": aero_errors(predicted[eligible] - observed[eligible], outputs)
            if eligible.any() else None,
        }
        if request_lift:
            output["lift_mode"] = "PointNet angle root solved without the VSPAERO angle as input"
            output["angle_mae_deg"] = (
                float(np.abs(predicted_alpha[eligible] - observed_alpha[eligible]).mean())
                if eligible.any() else None
            )
            for index, item in enumerate(output["cases"]):
                item["requested_cl"] = float(requested[index])
                item["angle_bracketed"] = bool(bracketed[index])
                item["observed_alpha_deg"] = float(observed_alpha[index])
                item["predicted_alpha_deg"] = float(predicted_alpha[index]) if bracketed[index] else None
        if "basis" in state:
            basis = WingShapeBasis.from_weights(state["basis"])
            codes = basis.encode(cloud)
            reconstructed = basis.decode(codes, cloud)
            deviation = (reconstructed - cloud).square().mean(dim=(1, 2, 3, 4)).sqrt()
            output["geometry_codes_beyond_trained_box"] = int((codes.abs() > basis.bounds).any(1).sum())
            output["geometry_reconstruction_rmse_in_source_units"] = (
                deviation * state["length_scale"]
            ).tolist()
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--solve-lift", action="store_true",
                        help="Solve angle from the target lift using a fixed-angle checkpoint.")
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, replay(args.model, args.data, args.provenance, args.solve_lift))


if __name__ == "__main__":
    main()

