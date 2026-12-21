"""Apply the selected offline workflows from PAVANA's matched fivefold study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ps.core import digest, read, save
from .airfoil_tandem import (
    Inverse, ShapeBasis, assert_inside, by_names, nearest_distance, output_values,
    profile_from_file, project_to_shape_support, resample, standardize, write_profile,
)
from .gs_ed import GaussianSurrogate, INFERENCE_SAMPLES
from .gs_ed_fivefold import BASELINES, OUTPUT, SOURCES, SUMMARY, WORK, existing_model


OFFLINE_ROUTES = {
    "transonic-vtdd": "gs_ed_forward_only",
    "transonic-fixed-lift": "gs_ed_mean_tandem",
    "subsonic-ham2d": "gs_ed_mean_tandem",
}

# These are the saved checkpoints from the matched fivefold comparison, in fold order.
CHECKPOINT_SHA256 = {
    "transonic-vtdd": (
        "e2c7e361367fffdd8bd68ded4971a2412e775b4e7c3d7ebd84cdd245d6d1520d",
        "a87d9f41c8cbc324dbe2ac78c9d46ad88c043aa59f32cc10d64f2f1775707eb8",
        "f9871a58be3775b93d02c234a487db23e2a5cead7fce79706e5cf8e7566c530e",
        "5d8476c4b2abdc1d3e7f91dc1f17db3242393212b37daeb31238f1120b9bd164",
        "6088df6f7619720149bdaf26e73650ffa175cd1e7cccd835467bb0ca0319aad9",
    ),
    "transonic-fixed-lift": (
        "0412252bdea5f5cdd3733d414e5348d4fe8cd37e96dcbe7a3ead6727885707fe",
        "581cfd14e3e904993b839d732d3a37d0fda9fbb052402abbe383d99f5601cd95",
        "182e9cb5298f3ccda69438ab78c27bfe22528fab9253ee4d3a9be8f4749d1eb4",
        "523f0aedec90b75316243974769341693f281658d13b603e7d0566b3226fc772",
        "9fa4de27c35833cd68b7f6b210178b64cf066ef99c5809e08bd424d5a3d00d89",
    ),
    "subsonic-ham2d": (
        "43626b2a28351e049899cc88941107c1948ef8e3fabfa69ce9ec9053e231195d",
        "4ba84279bc236275beaf909c25d2661eee61bc4e432ef78cde0f00de483c4489",
        "8135ce16c05614f18492c235d7bcabf37587d6da9ffbfb9b49fc1acb99c1aed6",
        "190eb6044bbbd4f11cd0bbed8da8c859d5470fc0550b7e4be4b31f781d6da042",
        "8c9cbbcb68cf98fb196ab7e804344dcd65df17f58eb6c5e48c0f991e681a66a7",
    ),
}


def load_selected(dataset, fold):
    root = OUTPUT / dataset / f"fold-{fold}"
    source, manifest = (WORK / relative for relative in SOURCES[dataset])
    historic = BASELINES / dataset / f"fold-{fold}"
    protocol = read(historic.parent / "protocol.json")
    summary = read(SUMMARY / f"{dataset}.json")
    checkpoint = root / "model.pt"
    sha = CHECKPOINT_SHA256[dataset][fold - 1]
    if digest(checkpoint) != sha:
        raise ValueError(f"Selected {dataset} fold {fold} checkpoint differs from the matched study")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta = state["normalization"]
    if (meta != read(historic / "checkpoint/model.json") or summary["dataset"] != dataset
            or summary["dataset_sha256"] != protocol["dataset_sha256"]
            or any(meta[key] != protocol[key] for key in ("dataset_sha256", "dataset_manifest_sha256"))
            or digest(source) != meta["dataset_sha256"] or digest(manifest) != meta["dataset_manifest_sha256"]):
        raise ValueError(f"The selected fold and source files disagree about the {dataset} provenance")
    previous = read(historic / "comparison.json")
    current = read(root / "comparison.json")
    if (previous["fold"] != fold or current["fold"] != fold
            or current["reference_checkpoint_sha256"] != previous["checkpoint_sha256"]):
        raise ValueError("The selected GS-ED fold is for a different historical support neighborhood")
    support = existing_model(historic, previous, "cpu")
    model = GaussianSurrogate(len(meta["condition_names"]), len(meta["output_names"])).eval()
    model.load_state_dict(state["gs_ed"])
    return source, manifest, checkpoint, sha, state, meta, support, model


def check_conditions(request, archive, meta, joint):
    names = meta["condition_names"]
    if archive["condition_names"].tolist() != names or archive["output_names"].tolist() != meta["output_names"]:
        raise ValueError("The source schema differs from the selected fold")
    raw = by_names(request.get("conditions"), names, "conditions")
    values = np.asarray([request["conditions"][name] for name in names], dtype=np.float64)
    archive_conditions = archive["conditions"]
    exact_rows = np.count_nonzero(np.equal(archive_conditions, values).all(axis=1))
    if not exact_rows:
        raise ValueError("Operating conditions must match an exact measured row in the selected cohort")
    assert_inside(raw, meta, "condition", names)
    standardized = standardize(raw, meta, "condition")[None]
    if float(nearest_distance(standardized, joint[:, :len(names)])) > meta["condition_support_distance"] + 1e-5:
        raise ValueError("The operating conditions are outside this fold's training support")
    return standardized, int(exact_rows)


def input_geometry(request, request_path, archive):
    if ("airfoil" in request) == ("archive_row" in request):
        raise ValueError("Prediction needs one airfoil path or one 1-based archive_row")
    if "archive_row" in request:
        row = request["archive_row"]
        if type(row) is not int or not 1 <= row <= len(archive["conditions"]):
            raise ValueError("archive_row must be a 1-based geometry row in the selected cohort")
        field = "shapes" if "shapes" in archive else "shape"
        shape = torch.from_numpy(resample(archive[field][row - 1], archive["x"]))[None]
        return shape, {"archive_row": row}
    if not isinstance(request["airfoil"], str):
        raise ValueError("airfoil must be a Selig coordinate file path")
    path = (request_path.parent / request["airfoil"]).resolve()
    return profile_from_file(path)[None], {"airfoil": str(path), "airfoil_sha256": digest(path)}


def inverse_proposals(args, request, model, state, meta, support, conditions):
    names = meta["output_names"]
    raw = by_names(request.get("targets"), names, "targets")
    assert_inside(raw, meta, "output", names)
    if (raw[meta["log_columns"]] <= 0).any():
        raise ValueError("Targets for logarithmic coefficients must be positive")
    transformed = raw.clone()
    transformed[meta["log_columns"]] = transformed[meta["log_columns"]].log()
    goal = standardize(transformed, meta, "output")[None]
    joint_distance = float(nearest_distance(torch.cat((conditions, goal), dim=1), support["joint_reference"]))
    if joint_distance > meta["joint_support_distance"]:
        raise ValueError("The target and operating conditions are outside this fold's joint training support")

    basis = ShapeBasis.from_weights(state["basis"])
    inverse = Inverse(len(meta["condition_names"]), len(names), meta["modes"]).eval()
    inverse.load_state_dict(state["inverse"])
    native = basis(inverse(goal, conditions, basis.bounds))[0]
    refs = support["shape_reference"]
    radius = meta["shape_support_distance"]
    shapes, original_distances, retained = project_to_shape_support(native, refs, radius)
    distances = nearest_distance(shapes.flatten(1), refs)
    mean, spread = model.distribution(shapes, conditions.expand(len(shapes), -1))
    scores = (mean - goal).square().mean(dim=1)
    accepted, rejected = [], []
    moment_name = next((name for name in names if name in {"cm", "cmy"}), None)
    if args.max_extra_abs_moment is not None and moment_name is None:
        raise ValueError("This solver archive does not have a pitching-moment output")
    for index in scores.argsort().tolist():
        shape = shapes[index]
        thickness = shape[0] - shape[1]
        maximum_thickness = float(thickness.max())
        predicted = output_values(mean[index], meta)
        receipt = {"proposal_id": index + 1, "prediction": predicted, "shape_distance": float(distances[index]),
                   "original_shape_distance": float(original_distances[index]),
                   "retained_shape_fraction": float(retained[index]), "max_thickness_over_chord": maximum_thickness,
                   "normalized_mean_target_mse": float(scores[index]),
                   "normalized_predictive_std": dict(zip(names, spread[index].tolist(), strict=True))}
        try:
            if not torch.isfinite(shape).all() or (thickness < -2e-6).any() or maximum_thickness < 1e-3:
                raise ValueError("The proposed section crosses or has degenerate thickness")
            if distances[index] > radius:
                raise ValueError("The proposed section is outside this fold's shape support")
            if args.minimum_thickness is not None and maximum_thickness < args.minimum_thickness:
                raise ValueError("The proposed section is thinner than the required reference")
            if args.max_extra_abs_moment is not None and (
                abs(predicted[moment_name]) - abs(request["targets"][moment_name]) > args.max_extra_abs_moment
            ):
                raise ValueError("The predicted additional absolute pitching moment exceeds the requested screen")
            assert_inside(torch.tensor(list(predicted.values())), meta, "output", names)
        except ValueError as error:
            rejected.append({**receipt, "reason": str(error)})
            continue
        if args.output:
            path = args.output / f"airfoil-{index + 1}.dat"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_profile(path, shape)
            receipt["airfoil"] = str(path.resolve())
            receipt["airfoil_sha256"] = digest(path)
        accepted.append(receipt)
    return {"status": "proposals_ready" if accepted else "no_supported_proposals", "targets": request["targets"],
            "target_joint_support_distance": joint_distance, "minimum_thickness_over_chord": args.minimum_thickness,
            "maximum_extra_absolute_moment": args.max_extra_abs_moment,
            "proposals": accepted, "rejected_proposals": rejected}


@torch.inference_mode()
def evaluate(args):
    route = OFFLINE_ROUTES[args.dataset]
    if args.command == "propose" and route != "gs_ed_mean_tandem":
        raise ValueError("VT-DD is forward-only because the matched study established no inverse winner")
    source, manifest, checkpoint, sha, state, meta, support, model = load_selected(args.dataset, args.fold)
    request = read(args.request)
    if not isinstance(request, dict):
        raise ValueError("The request must be a JSON object")
    with np.load(source, allow_pickle=False) as archive:
        conditions, matches = check_conditions(request, archive, meta, support["joint_reference"])
        if args.command == "predict":
            shape, geometry = input_geometry(request, args.request, archive)
            distance = float(nearest_distance(shape.flatten(1), support["shape_reference"]))
            if distance > meta["shape_support_distance"]:
                raise ValueError("The airfoil is outside this fold's calibrated shape support")
            mean, spread = model.distribution(shape, conditions)
            predicted = output_values(mean[0], meta)
            assert_inside(torch.tensor(list(predicted.values())), meta, "output", meta["output_names"])
            result = {"status": "prediction_ready", "input_geometry": geometry, "prediction": predicted,
                      "shape_support_distance": distance,
                      "normalized_predictive_std": dict(zip(meta["output_names"], spread[0].tolist(), strict=True))}
        else:
            result = inverse_proposals(args, request, model, state, meta, support, conditions)
    return {"format": "pavana-gs-ed-selected-offline-v1", "route": route, "operation": args.command,
            "dataset": args.dataset, "fold": args.fold, "conditions": request["conditions"],
            "exact_measured_condition_rows": matches, "dataset_sha256": meta["dataset_sha256"],
            "source_manifest": str(manifest), "source_manifest_sha256": meta["dataset_manifest_sha256"],
            "checkpoint": str(checkpoint), "checkpoint_sha256": sha, "request_sha256": digest(args.request),
            "predictive_draws": INFERENCE_SAMPLES, "native_solver_calls": 0,
            "benchmark_promotion_eligible": False,
            "evidence_scope": "Published 2D cohort, fixed measured operating condition, geometry-only surrogate. Predicted coefficients and normalized spread require matched solver validation for a design claim.",
            **result}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("predict", "propose"))
    parser.add_argument("--dataset", choices=OFFLINE_ROUTES, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--output", type=Path, help="Directory for the receipt and any accepted sections")
    parser.add_argument("--minimum-thickness", type=float, help="Minimum maximum thickness/chord for proposals")
    parser.add_argument("--max-extra-abs-moment", type=float, help="Maximum predicted extra absolute moment relative to the target moment")
    args = parser.parse_args(argv)
    limit = args.minimum_thickness
    if limit is not None and (args.command != "propose" or not 0 < limit < 1):
        parser.error("--minimum-thickness requires propose and a fraction between zero and one")
    if args.max_extra_abs_moment is not None and (args.command != "propose" or not 0 <= args.max_extra_abs_moment < 1):
        parser.error("--max-extra-abs-moment requires propose and a finite limit between zero and one")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    try:
        result = evaluate(args)
        if args.output:
            save(args.output / ("prediction.json" if args.command == "predict" else "proposals.json"), result)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
