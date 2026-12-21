"""Use the VSPAERO-trained tandem ensemble to propose matched-lift A-71 sections."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .airfoil_fivefold import normalizers
from .airfoil_tandem import Dataset, Inverse, PointNet, ShapeBasis, resample, sha256, write_json
from .vspaero_airfoil_study import THIN, STATION, X, MODEL, curves, perturb, section, wing_node


LIFT = np.array([.30, .35, .40])
ALPHA = np.linspace(0., 3., 49)
MOMENT_ALLOWANCE = .005
SEED_FOLDS = 5


def matched_lift(polar, angles):
    """Interpolate only between samples on an increasing lift curve."""
    lift, drag, pitch = polar.T
    if not np.isfinite(polar).all() or (np.diff(lift) <= 0).any():
        return None
    if lift[0] > LIFT[0] or lift[-1] < LIFT[-1] or (drag <= 0).any():
        return None
    return np.array([np.interp(LIFT, lift, values) for values in (angles, drag, pitch)]).T


def archive_envelope(manifest):
    cases, offsets = [], []
    for attempt in manifest["attempts"]:
        if attempt["status"] != "accepted":
            continue
        polar = np.array([row["outputs"] for row in attempt["rows"]])
        point = matched_lift(polar, manifest["alpha_deg"])
        if point is not None:
            cases.append(point)
            offsets.append([attempt[f"{term}_offset_over_chord"] for term in THIN.offsets])
    cases, offsets = np.array(cases), np.array(offsets)
    baseline, = cases[(offsets == 0).all(1)]
    return cases, offsets, baseline


class Tandem:
    def __init__(self, checkpoint, device, dataset_digest, manifest_digest):
        meta = json.loads((checkpoint / "model.json").read_text(encoding="utf8"))
        if (meta["dataset_sha256"], meta["dataset_manifest_sha256"]) != (dataset_digest, manifest_digest):
            raise ValueError(f"Training provenance does not match the VSPAERO archive at {checkpoint}")
        if meta["condition_names"] != ["mach", "alpha_deg", "reynolds"] or meta["output_names"] != ["cl", "cdiw", "cmy"]:
            raise ValueError(f"Unexpected VSPAERO model channel names at {checkpoint}")
        weights = torch.load(checkpoint / "model.pt", map_location=device, weights_only=True)
        self.forward = PointNet(3, 3).to(device).eval()
        self.forward.load_state_dict(weights["forward"])
        self.inverse = Inverse(3, 3, meta["modes"]).to(device).eval()
        self.inverse.load_state_dict(weights["inverse"])
        self.basis = ShapeBasis.from_weights(weights["basis"]).to(device)
        self.condition, self.output, self.physical = normalizers(meta, device)
        self.digest = sha256(checkpoint / "model.pt")
        self.device = device

    @torch.inference_mode()
    def propose(self, conditions, targets):
        c = self.condition(conditions)
        y = self.output(targets)
        latents = self.inverse(y, c, self.basis.bounds)
        return self.basis(latents).flatten(0, 1).cpu().numpy()

    @torch.inference_mode()
    def predict(self, conditions, shapes):
        c = self.condition(conditions)
        predictions = []
        for start in range(0, len(shapes), 128):
            x = torch.as_tensor(shapes[start:start + 128], device=self.device)
            geometry = self.forward.encode(x)
            batch = len(geometry)
            data = torch.cat((geometry[:, None].expand(-1, len(c), -1), c.expand(batch, -1, -1)), dim=2)
            predictions.append(self.physical(self.forward.response(data)))
        return np.concatenate(predictions)


def requests(archive, reference):
    """Give the inverse network attainable low-drag/pitch targets at several alphas."""
    conditions, targets = [], []
    for index, lift in enumerate(LIFT):
        alpha, drag, pitch = archive[:, index, :].T
        for angle in np.quantile(alpha, [0., .2, .4, .6, .8, 1.]):
            for cdiw in np.quantile(drag, [0., .10, .25, .50]):
                for cmy in np.quantile(pitch, [.05, .35, .65, .90]):
                    conditions.append([reference["MachStart"], angle, reference["ReCref"]])
                    targets.append([lift, cdiw, cmy])
    return np.array(conditions), np.array(targets)


def fit_camber(profiles, base, bounds):
    """Project learned shapes onto the two measured modes, preserving thickness."""
    zero = resample(base[None], X)[0].mean(0)
    modes = np.column_stack([
        resample(perturb(base, step[0], step[1], THIN)[None], X)[0].mean(0) - zero
        for step in [(1., 0.), (0., 1.)]
    ])
    offsets = (profiles.mean(1) - zero) @ np.linalg.pinv(modes).T
    return np.clip(offsets, *bounds)


def predict_candidates(models, reference, base, offsets, baseline):
    conditions = np.column_stack((
        np.full_like(ALPHA, reference["MachStart"]), ALPHA, np.full_like(ALPHA, reference["ReCref"]),
    ))
    shapes = resample(np.array([perturb(base, *pair, THIN) for pair in offsets]), X)
    predictions = np.stack([model.predict(conditions, shapes) for model in models])
    records = {}
    for column, pair in enumerate(offsets):
        matched = [matched_lift(polar, ALPHA) for polar in predictions[:, column]]
        if any(point is None for point in matched):
            continue
        matched = np.stack(matched)
        mean = matched.mean(0)
        model_scores = (matched[:, :, 1] / baseline[None, :, 1]).mean(1)
        records[tuple(pair)] = {
            "predicted_alpha_cdiw_cmy": mean.tolist(),
            "mean_drag_ratio": float(model_scores.mean()),
            "fold_model_ratio_sd": float(model_scores.std()),
            "worst_drag_ratio": float(max(mean[:, 1] / baseline[:, 1])),
            "nominal_drag_ratio": float(mean[1, 1] / baseline[1, 1]),
            "worst_extra_abs_cmy": float(max(np.abs(mean[:, 2]) - np.abs(baseline[:, 2]))),
        }
    return records


def pick_candidates(records, archive, archive_offsets, baseline, qwen_choices):
    choices = {}

    def add(pair, role, prediction):
        if pair != (0., 0.) and pair not in choices:
            choices[pair] = {"role": role, "surrogate": prediction}

    balanced = [pair for pair, row in records.items() if row["worst_extra_abs_cmy"] <= MOMENT_ALLOWANCE]
    ranking_keys = {"mean": "mean_drag_ratio", "moment": "mean_drag_ratio",
                    "worst_point": "worst_drag_ratio", "nominal": "nominal_drag_ratio"}
    for role in dict.fromkeys([*qwen_choices, "mean", "moment", "worst_point", "nominal"]):
        domain = balanced if role == "moment" else records
        if len(domain):
            pair = min(domain, key=lambda pair: records[pair][ranking_keys[role]])
            add(pair, f"tandem-{role}", records[pair])
    ranked = sorted(records, key=lambda pair: records[pair]["mean_drag_ratio"])
    span = np.ptp(archive_offsets, axis=0)
    for pair in ranked:
        if len(choices) >= 8:
            break
        if all(np.linalg.norm((np.array(pair) - other) / span) >= .075 for other in choices):
            add(pair, "tandem-varied", records[pair])
    historical = (archive[:, :, 1] / baseline[:, 1]).mean(1)
    small_pitch = (np.abs(archive[:, :, 2]) - np.abs(baseline[:, 2])).max(1)
    for label, index in [("archived-drag-control", int(historical.argmin())),
                         ("archived-pitch-control", int(np.where(small_pitch <= MOMENT_ALLOWANCE, historical, np.inf).argmin()))]:
        pair = tuple(archive_offsets[index])
        if pair in choices:
            choices[pair]["archive_control"] = label
        else:
            add(pair, label, records.get(pair))
    return [{
        "id": f"section-{i + 1:02d}",
        **{f"{term}_offset_over_chord": float(value) for term, value in zip(THIN.offsets, pair, strict=True)},
        **fields,
    } for i, (pair, fields) in enumerate(choices.items())]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qwen-choice", action="append", choices=["mean", "worst_point", "nominal", "moment"], default=[])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf8"))
    archive_path = args.manifest.parent / "dataset.npz"
    archive_digest, manifest_digest = sha256(archive_path), sha256(args.manifest)
    data = Dataset.load(archive_path)
    if archive_digest != manifest["dataset_sha256"] or len(data.shapes) != manifest["accepted_shapes"]:
        raise ValueError("Invalid VSPAERO training archive")
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    models = [
        Tandem(args.checkpoint_root / f"fold-{i + 1}/checkpoint", device, archive_digest, manifest_digest)
        for i in range(SEED_FOLDS)
    ]
    archive, archive_offsets, baseline = archive_envelope(manifest)
    reference = manifest["reference"]
    conditions, targets = requests(archive, reference)
    base = section(curves(wing_node(MODEL)[0])[STATION], X)
    bounds = (archive_offsets.min(0), archive_offsets.max(0))
    learned = np.concatenate([fit_camber(model.propose(conditions, targets), base, bounds) for model in models])
    offsets = np.unique(learned.round(5), axis=0)
    records = predict_candidates(models, reference, base, offsets, baseline)
    if not records:
        raise RuntimeError("The ensemble generated no comparable matched-lift proposals")
    finalists = pick_candidates(records, archive, archive_offsets, baseline, args.qwen_choice)
    write_json(args.output, {
        "objective": "Minimize mean wake-induced drag ratio across three fixed CL values",
        "lift_targets": LIFT.tolist(),
        "mach": reference["MachStart"],
        "reynolds": reference["ReCref"],
        "baseline_interpolated_alpha_cdiw_cmy": baseline.tolist(),
        "moment_tradeoff_max_extra_abs_cmy": MOMENT_ALLOWANCE,
        "offset_bounds": dict(zip(THIN.offsets, np.stack(bounds).T.tolist(), strict=True)),
        "seed_model_digests": [model.digest for model in models],
        "source_manifest_sha256": manifest_digest,
        "source_dataset_sha256": archive_digest,
        "tandem_inverse_proposals": len(learned),
        "distinct_bounded_proposals": len(offsets),
        "supported_proposals": len(records),
        "qwen_challenger_priority": args.qwen_choice,
        "candidates": finalists,
    })
    print(f"Saved {len(finalists)} finalists from {len(learned)} tandem proposals to {args.output}", flush=True)


if __name__ == "__main__":
    main()
