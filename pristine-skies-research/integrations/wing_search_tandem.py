"""Auditable 3D PointNet advisory for the native A-71 camber search."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .airfoil_tandem import sha256
from .wing_tandem import WingShapeBasis, WingTandemInverse, freeze_forward, frozen_forward_predictions
from .wing_tandem_replay import load_model
from .wing_tandem_train import WingCases


INPUTS = ("mach", "alpha_deg", "reynolds")
OUTPUTS = ("cl", "cdiw", "cmy")
LIFT = (.30, .35, .40)
LIFT_TOLERANCE = 2e-5
CAMBER_BOUNDS = (.0015, .0015, .0075, .01125, .0015, .0015)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def native_controls(manifest, groups):
    controls = {}
    for source in manifest["source_archives"]:
        path = Path(source["source"])
        if sha256(path) != source["sha256"] or sha256(path.with_suffix(".json")) != source["manifest_sha256"]:
            raise ValueError(f"The native geometry source changed: {path.name}")
        with np.load(path, allow_pickle=False) as data:
            offsets = data["offsets_over_chord"]
            if offsets.shape[1] == 2:
                offsets = np.pad(offsets, ((0, 0), (2, 2)))  # Original archive varied the kink only.
            if offsets.shape[1] != 6:
                raise ValueError("Expected root, kink and tip fore/aft camber controls")
            controls.update({f"{path.stem}/{group}": row for group, row in zip(data["groups"], offsets, strict=True)})
    return np.asarray([controls[group] for group in groups], dtype=np.float64)


def complete_points(receipt):
    points = receipt.get("matched_points") or []
    if len(points) != len(LIFT):
        return None
    try:
        rows = sorted((tuple(float(point[key]) for key in ("target_cl", "actual_cl", "alpha_deg", "cdiw", "cmy"))
                       for point in points))
    except (KeyError, TypeError, ValueError):
        return None
    vector = np.asarray(rows)
    if (not np.isfinite(vector).all() or not np.allclose(vector[:, 0], LIFT, atol=1e-7, rtol=0)
            or np.max(np.abs(vector[:, 1] - vector[:, 0])) > LIFT_TOLERANCE or (vector[:, 3] <= 0).any()):
        return None
    return vector


def plateau_diagnostics(rows, window=32, bounds=CAMBER_BOUNDS):
    """Collect solver run coverage and measured drag changes over recent distinct designs."""
    recent = list(rows)[-window:]
    usable, rejected = {}, 0
    for row in recent:
        points = complete_points(row)
        offsets = np.asarray(row.get("offsets", []), dtype=float).reshape(-1)
        if points is None or offsets.shape != (6,) or not np.isfinite(offsets).all():
            rejected += 1
            continue
        usable[tuple(offsets)] = (row, points)
    boundary_share, best, improvement = None, None, None
    if usable:
        offsets = np.asarray(list(usable))
        boundary_share = float(np.any(np.isclose(np.abs(offsets), bounds, atol=1e-6, rtol=0), axis=1).mean())
        values = list(usable.values())
        archived_first = values[0][1][:, 3]
        ranking = [(float(np.mean(points[:, 3] / archived_first)), row) for row, points in values]
        ratio, selected = min(ranking, key=lambda item: item[0])
        best = selected.get("candidate_id", selected.get("id"))
        improvement = 100. * (1. - ratio)
    return {
        "recent_receipts": len(recent), "unique_complete_designs": len(usable),
        "incomplete_or_outside_lift_tolerance": rejected, "boundary_share": boundary_share,
        "best_candidate_id": best, "drag_improvement_vs_first_complete_percent": improvement,
        "guidance": ("Use native challenger solves across distinct interior controls."
                     if boundary_share is not None and boundary_share >= .5 else
                     "Compare advisory errors at measured alpha before trusting drag ranking."),
        "benchmark_promotion_eligible": False,
    }


class WingSearchTandem:
    """Project checkpoint proposals into the geometry controls the native solver installs."""

    def __init__(self, model_dir, dataset_path, bounds=CAMBER_BOUNDS):
        self.forward, state, self.report = load_model(Path(model_dir))
        self.forward = freeze_forward(self.forward)
        if any(list(names) != self.report[key] for key, names in (("condition_names", INPUTS), ("target_names", OUTPUTS))):
            raise ValueError("Expected the native fixed-alpha CL/CDiw/CMy PointNet checkpoint")
        path = Path(dataset_path)
        digest = sha256(path)
        provenance = self.report["source_provenance"]
        manifest_path = Path(provenance["file"])
        if digest != self.report["input_sha256"] or sha256(manifest_path) != provenance["sha256"]:
            raise ValueError("Geometry calibration must use the checkpoint's original authenticated archive")
        manifest = read(manifest_path)
        if manifest["archive_sha256"] != digest:
            raise ValueError("Solver conventions manifest differs from the archive")
        self.data = WingCases.load(path, self.report["seed"])
        self.bounds = np.broadcast_to(np.asarray(bounds, dtype=np.float64), (6,)).copy()
        if not np.isfinite(self.bounds).all() or (self.bounds <= 0).any():
            raise ValueError("Every camber bound must be finite and positive")
        self.basis = WingShapeBasis.from_weights(state["basis"])
        self.inverse = WingTandemInverse(3, 3, self.basis.mode_count, heads=state["heads"]).eval()
        self.inverse.load_state_dict(state["inverse"])
        self.scalers = state["scalers"]
        self.length_scale = state["length_scale"]
        processed = (self.data.geometry - self.data.geometry[:, :1, :, :1].mean(2, keepdims=True)) / self.length_scale
        self.cloud_size = processed.shape[1:]
        self.clouds = torch.as_tensor(processed, dtype=torch.float32)
        offsets = native_controls(manifest, self.data.groups)
        training = self.data.splits["train"]
        fitting = np.unique(self.data.case_geometry[training])
        self.control_min = offsets[fitting].min(axis=0)
        self.control_max = offsets[fitting].max(axis=0)
        design = self.design_matrix(offsets[fitting])
        self.affine, _, rank, _ = np.linalg.lstsq(design, processed[fitting].reshape(len(fitting), -1), rcond=None)
        if rank != 7:
            raise ValueError("Native training receipts do not identify all six geometry controls")
        height_modes = self.affine[1:, 2::3]
        self.project_height = np.linalg.pinv(height_modes)
        self.control_support = self.basis.encode(self.clouds[fitting]).detach()
        self.support_limit = self.report["inverse"]["support_distance_limit"]
        self.condition_range = self.data.conditions[training]
        self.length_rmse = {}
        for fold, rows in self.data.splits.items():
            indices = np.unique(self.data.case_geometry[rows])
            difference = self.geometry(offsets[indices], bound=False) - self.clouds[indices]
            self.length_rmse[fold] = float(difference.square().mean().sqrt()) * self.length_scale

    def design_matrix(self, offsets):
        return np.column_stack((np.ones(len(offsets)), offsets / self.bounds))

    def geometry(self, offsets, *, bound=True):
        offsets = np.asarray(offsets, dtype=np.float64).reshape(-1, 6)
        if bound and np.any(np.abs(offsets) > self.bounds + 1e-12):
            raise ValueError("Candidate exceeds native camber bounds")
        xyz = (self.design_matrix(offsets) @ self.affine).reshape(-1, *self.cloud_size)
        return torch.as_tensor(xyz, dtype=torch.float32)

    def normalize(self, values, kind):
        return (torch.as_tensor(values, dtype=torch.float32) - self.scalers[f"{kind}_mean"]) / self.scalers[f"{kind}_scale"]

    def in_conditions(self, conditions):
        conditions = np.asarray(conditions)
        tolerance = 2e-6 * np.maximum(np.abs(self.condition_range.mean(0)), 1)
        return ((conditions >= self.condition_range.min(0) - tolerance)
                & (conditions <= self.condition_range.max(0) + tolerance)).all(axis=1)

    @torch.no_grad()
    def support(self, offsets):
        """Check installed bounds and learned geometry coverage independently."""
        offsets = np.asarray(offsets, dtype=np.float64).reshape(-1, 6)
        codes = self.basis.encode(self.geometry(offsets, bound=False))
        distance = torch.cdist(codes, self.control_support).amin(dim=1).numpy()
        permitted = (np.abs(offsets) <= self.bounds + 1e-12).all(axis=1)
        in_controls = ((offsets >= self.control_min - 1e-12) & (offsets <= self.control_max + 1e-12)).all(axis=1)
        return permitted & in_controls & (distance <= self.support_limit), distance

    @torch.no_grad()
    def predict(self, offsets, conditions):
        conditions = np.asarray(conditions, dtype=float).reshape(-1, 3)
        if not np.isfinite(conditions).all() or not self.in_conditions(conditions).all():
            raise ValueError("Requested conditions exceed the calibrated fixed-alpha flight envelope")
        cloud = self.geometry(offsets)
        if len(cloud) == 1:
            cloud = cloud.expand(len(conditions), *cloud.shape[1:])
        scaled = self.forward(cloud, self.normalize(conditions, "condition"))
        return (scaled * self.scalers["target_scale"] + self.scalers["target_mean"]).numpy()

    @torch.no_grad()
    def matched_predictions(self, offsets):
        """Solve the surrogate for all three requested lift points within its alpha envelope."""
        clouds = self.geometry(offsets)
        features = self.forward.encode(clouds).repeat_interleave(len(LIFT), dim=0)
        conditions = torch.from_numpy(np.tile(self.condition_range[0], (len(features), 1)))
        requested = torch.tensor(LIFT).repeat(len(clouds))
        low = torch.full_like(requested, float(self.condition_range[:, 1].min()))
        high = torch.full_like(requested, float(self.condition_range[:, 1].max()))

        def score(angle):
            conditions[:, 1] = angle
            prediction = self.forward.predict_from_features(features, self.normalize(conditions, "condition"))
            return prediction * self.scalers["target_scale"] + self.scalers["target_mean"]

        cl = torch.stack([score(torch.lerp(low, high, fraction))[:, 0] for fraction in np.linspace(0, 1, 9)])
        valid = (cl[0] <= requested) & (cl[-1] >= requested) & (cl.diff(dim=0) > 0).all(dim=0)
        for _ in range(18):
            midpoint = (low + high) * .5
            below = score(midpoint)[:, 0] < requested
            low = torch.where(below, midpoint, low)
            high = torch.where(below, high, midpoint)
        angle = (low + high) * .5
        predictions = score(angle)
        valid &= (predictions[:, 0] - requested).abs() <= LIFT_TOLERANCE
        valid &= torch.isfinite(predictions).all(dim=1) & (predictions[:, 1] > 0)
        return (valid.reshape(-1, len(LIFT)).all(dim=1).numpy(),
                torch.cat((angle.unsqueeze(1), predictions), dim=1).reshape(-1, len(LIFT), 4).numpy())

    @torch.no_grad()
    def propose(self, conditions, targets, limit=8, anchor_offsets=None):
        conditions = np.asarray(conditions, dtype=np.float64).reshape(-1, 3)
        targets = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
        if conditions.shape != targets.shape or not np.isfinite(targets).all():
            raise ValueError("Expected paired physical flight conditions and targets")
        inside = self.in_conditions(conditions)
        if not inside.any():
            return []
        conditions, targets = conditions[inside], targets[inside]
        c, y = self.normalize(conditions, "condition"), self.normalize(targets, "target")
        offset = np.zeros(6) if anchor_offsets is None else np.asarray(anchor_offsets)
        if not self.support(offset)[0][0]:
            return []
        template = self.geometry(offset).expand(len(c), *self.cloud_size)
        latents = self.inverse(y, c, self.basis.bounds)
        generated = self.basis(latents, template).flatten(0, 1)
        heights = generated[..., 2].flatten(1).numpy()
        uncapped = (heights - self.affine[0, 2::3]) @ self.project_height * self.bounds
        offsets = np.round(np.clip(uncapped, -self.bounds, self.bounds), 9)
        installed = self.geometry(offsets)
        supported, distance = self.support(offsets)
        repeated_conditions = np.repeat(conditions, self.inverse.heads, axis=0)
        predicted = self.predict(offsets, repeated_conditions)
        errors = (self.normalize(predicted, "target") - y.repeat_interleave(self.inverse.heads, dim=0)).square().mean(1)
        projected_rmse = (installed - generated).square().flatten(1).mean(1).sqrt().numpy() * self.length_scale
        valid, matched = self.matched_predictions(np.vstack((offsets, offset.reshape(1, 6))))
        proposals = {}
        for index in errors.argsort().tolist():
            if not supported[index]:
                continue
            query = index // self.inverse.heads
            matched_points = [
                dict(zip(("target_cl", "alpha_deg", *OUTPUTS), (lift, *point.tolist()), strict=True))
                for lift, point in zip(LIFT, matched[index], strict=True)
            ] if valid[index] else None
            ratio = float(np.mean(matched[index, :, 2] / matched[-1, :, 2])) if valid[index] and valid[-1] else None
            proposals.setdefault(tuple(offsets[index]), {
                "offsets": offsets[index].tolist(), "query_index": int(np.flatnonzero(inside)[query]),
                "conditions": dict(zip(INPUTS, conditions[query].tolist(), strict=True)),
                "requested": dict(zip(OUTPUTS, targets[query].tolist(), strict=True)),
                "predicted": dict(zip(OUTPUTS, predicted[index].tolist(), strict=True)),
                "predicted_matched_points": matched_points,
                "predicted_matched_drag_ratio_vs_anchor": ratio,
                "projection_xyz_rmse_m": float(projected_rmse[index]),
                "latent_support_distance": float(distance[index]),
                "checkpoint_sha256": self.report["checkpoint_sha256"],
                "source": "tandem", "benchmark_promotion_eligible": False,
            })
        return list(proposals.values())[:limit]

    def gradient_probe(self):
        rows = self.data.splits["test"][:4]
        clouds = self.clouds[self.data.case_geometry[rows]]
        c = self.normalize(self.data.conditions[rows], "condition")
        y = self.normalize(self.data.targets[rows], "target")
        state = {key: value.clone() for key, value in self.forward.state_dict().items()}
        with torch.inference_mode(False), torch.enable_grad():
            latents = self.inverse(y, c, self.basis.bounds)
            prediction = frozen_forward_predictions(self.forward, self.basis, latents, c, clouds)
            error = (prediction - y[:, None]).square().mean()
            gradients = torch.autograd.grad(error, tuple(self.inverse.parameters()))
        norm = float(torch.stack([part.square().sum() for part in gradients]).sum().sqrt())
        unchanged = all(torch.equal(tensor, state[key]) for key, tensor in self.forward.state_dict().items())
        return {"heldout_case_ids": self.data.case_ids[rows].tolist(), "inverse_gradient_l2": norm,
                "fixed_forward_bitwise": unchanged,
                "pass": bool(np.isfinite(norm) and norm > 0 and unchanged)}

    def compare(self, receipt):
        points = complete_points(receipt)
        offsets = np.asarray(receipt.get("offsets", ()), dtype=np.float64).reshape(-1)
        if points is None or offsets.shape != (6,) or not np.isfinite(offsets).all() or not self.support(offsets)[0][0]:
            return None
        conditions = np.tile(self.condition_range[0], (len(points), 1))
        conditions[:, 1] = points[:, 2]
        if not self.in_conditions(conditions).all():
            return None
        prediction = self.predict(offsets, conditions)
        actual = points[:, [1, 3, 4]]
        return prediction - actual

    def diagnose(self, rows=()):
        recent = list(rows)[-32:]
        evaluated = [(complete_points(row), result) for row in recent if (result := self.compare(row)) is not None]
        scored = np.asarray([result for _, result in evaluated])
        rank_agreement = None
        if len(evaluated) >= 2:
            observed_drag = np.stack([points[:, 3] for points, _ in evaluated])
            predicted_drag = observed_drag + scored[..., 1]
            reference = observed_drag[0]
            observed_score = (observed_drag / reference).mean(axis=1)
            predicted_score = (predicted_drag / reference).mean(axis=1)
            a, b = np.triu_indices(len(observed_score), k=1)
            observed_delta = observed_score[a] - observed_score[b]
            predicted_delta = predicted_score[a] - predicted_score[b]
            resolved = (np.abs(observed_delta) > 1e-6) & (np.abs(predicted_delta) > 1e-6)
            if resolved.any():
                rank_agreement = {
                    "compared_pairs": int(resolved.sum()),
                    "direction_agreement": float((observed_delta[resolved] * predicted_delta[resolved] > 0).mean()),
                    "observed_median_pair_drag_ratio_gap": float(np.median(np.abs(observed_delta[resolved]))),
                }
        return {
            **plateau_diagnostics(recent, bounds=self.bounds),
            "checkpoint_sha256": self.report["checkpoint_sha256"],
            "native_geometry_fit_xyz_rmse_m": self.length_rmse,
            "installed_absolute_control_bounds": self.bounds.tolist(),
            "calibrated_training_control_min": self.control_min.tolist(),
            "calibrated_training_control_max": self.control_max.tolist(),
            "validated_latent_distance_limit": self.support_limit,
            "heldout_frozen_gradient_probe": self.gradient_probe(),
            "telemetry_complete_receipts": len(evaluated),
            "drag_ranking_at_measured_alpha": rank_agreement,
            "prediction_error_at_measured_alpha": {
                name: {"mae": float(np.abs(scored[..., j]).mean()), "bias": float(scored[..., j].mean())}
                for j, name in enumerate(OUTPUTS)
            } if len(evaluated) else None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--receipts", type=Path)
    options = parser.parse_args()
    torch.set_num_threads(2)
    advisor = WingSearchTandem(options.model_dir, options.data)
    print(json.dumps(advisor.diagnose(read(options.receipts) if options.receipts else ()),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
