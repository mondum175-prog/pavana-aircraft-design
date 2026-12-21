"""Train and use a coupled PointNet-style section surrogate and inverse designer."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn


FORMAT = "pavana-airfoil-tandem-v1"
POINTS_PER_SURFACE = 65
HEADS = 3


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temporary.replace(path)


def sha256(path):
    with path.open("rb") as binary:
        return hashlib.file_digest(binary, "sha256").hexdigest()


def save_weights(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def copy_weights(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def cosine_grid():
    return (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, POINTS_PER_SURFACE))).astype(np.float32)


def resample(shapes, x):
    new_x = cosine_grid()
    if np.array_equal(x, new_x):
        return np.asarray(shapes, dtype=np.float32)
    right = np.searchsorted(x, new_x).clip(1, len(x) - 1)
    left = right - 1
    fraction = (new_x - x[left]) / (x[right] - x[left])
    return ((1 - fraction) * shapes[..., left] + fraction * shapes[..., right]).astype(np.float32)


@dataclass
class Dataset:
    shapes: np.ndarray
    conditions: np.ndarray
    outputs: np.ndarray
    geometry_index: np.ndarray
    groups: np.ndarray
    condition_names: list
    output_names: list

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            shape_key = "shapes" if "shapes" in archive else "shape"
            raw_shapes = np.asarray(archive[shape_key], dtype=np.float32)
            x = np.asarray(archive["x"], dtype=np.float64)
            conditions = np.asarray(archive["conditions"], dtype=np.float32)
            outputs = np.asarray(archive["outputs"], dtype=np.float32)
            groups = np.asarray(archive["group_ids"]).astype(str)
            c_names = archive["condition_names"].astype(str).tolist()
            y_names = archive["output_names"].astype(str).tolist()
        n = len(raw_shapes)
        if (x.ndim != 1 or len(x) < 16 or not np.isfinite(x).all() or abs(x[0]) > 1e-6
                or abs(x[-1] - 1) > 1e-6 or not np.all(np.diff(x) > 0)):
            raise ValueError("Expected normalized and strictly increasing chord coordinates, including 0 and 1")
        if (raw_shapes.shape != (n, 2, len(x)) or conditions.shape != (n, len(c_names))
                or outputs.shape != (n, len(y_names)) or groups.shape != (n,)
                or len(set(c_names)) != len(c_names) or len(set(y_names)) != len(y_names)
                or not c_names or not y_names):
            raise ValueError("Dataset shapes, condition names, output names, or geometry groups are inconsistent")
        if not all(np.isfinite(a).all() for a in (raw_shapes, conditions, outputs)):
            raise ValueError("Dataset contains nonfinite labels or geometry")
        thickness = raw_shapes[:, 0] - raw_shapes[:, 1]
        if np.any(thickness < -2e-6) or np.any(thickness.max(axis=1) < 1e-3):
            raise ValueError("Data contain crossed surfaces or degenerate thickness")
        shapes = resample(raw_shapes, x)

        # Repeated geometries remain together, even when the source supplies
        # multiple IDs for one airfoil. Explicit family groups remain intact.
        shape_indices, unique_shapes, owners = {}, [], {}
        parents = {}

        def owner(label):
            parents.setdefault(label, label)
            while label != parents[label]:
                parents[label] = parents[parents[label]]
                label = parents[label]
            return label

        geometry_index = np.empty(n, dtype=np.int64)
        for i, (shape, group) in enumerate(zip(shapes, groups, strict=True)):
            key = np.rint(shape * 1e6).astype(np.int32).tobytes()
            if key not in shape_indices:
                shape_indices[key] = len(unique_shapes)
                unique_shapes.append(shape)
                owners[key] = group
            parents[owner(group)] = owner(owners[key])
            geometry_index[i] = shape_indices[key]
        group_keys = np.asarray([owner(group) for group in groups])
        return cls(np.asarray(unique_shapes), conditions, outputs, geometry_index, group_keys, c_names, y_names)


def split_groups(groups, seed):
    unique = np.unique(groups)
    if len(unique) < 15:
        raise ValueError("At least 15 distinct geometry groups are required for held-out evaluation")
    ordered = np.random.default_rng(seed).permutation(unique)
    heldout = max(3, round(0.15 * len(ordered)))
    split = {"test": ordered[:heldout], "validation": ordered[heldout:2 * heldout], "train": ordered[2 * heldout:]}
    return {fold: np.flatnonzero(np.isin(groups, group_ids)) for fold, group_ids in split.items()}


class PointNet(nn.Module):
    """Permutation-invariant shared point features, pooled along the chord."""

    def __init__(self, condition_count, output_count):
        super().__init__()
        self.point_layers = nn.Sequential(nn.Linear(4, 48), nn.SiLU(), nn.Linear(48, 64), nn.SiLU())
        self.shape_layers = nn.Sequential(nn.Linear(64 * 8, 112), nn.SiLU(), nn.Linear(112, 80), nn.SiLU())
        self.response = nn.Sequential(nn.Linear(80 + condition_count, 128), nn.SiLU(),
                                      nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, output_count))
        x = torch.from_numpy(cosine_grid()).repeat(2)
        self.register_buffer("x", x)
        self.register_buffer("surface", torch.tensor([1., -1.]).repeat_interleave(POINTS_PER_SURFACE))
        centers = torch.tensor([0., 0.15, 0.35, 0.60, 0.82, 1.])
        weights = torch.exp(-0.5 * ((x[:, None] - centers[None, :]) / 0.12).square())
        self.register_buffer("chord_weights", weights / weights.sum(dim=0))

    def encode(self, shapes, order=None):
        height = shapes.flatten(1) * 10
        x = self.x.expand_as(height)
        side = self.surface.expand_as(height)
        points = torch.stack((x, height, side, x * height), dim=-1)
        weights = self.chord_weights
        if order is not None:
            points, weights = points[:, order], weights[order]
        point_features = self.point_layers(points)
        local = (weights.T @ point_features).flatten(1)
        pooled = torch.cat((point_features.amax(1), point_features.mean(1), local), dim=-1)
        return self.shape_layers(pooled)

    def forward(self, shapes, conditions):
        return self.response(torch.cat((self.encode(shapes), conditions), dim=-1))


class ShapeBasis(nn.Module):
    """Learn compact coordinates while keeping upper and lower surfaces ordered."""

    def __init__(self, shapes, modes):
        super().__init__()
        coordinates = self.geometry_coordinates(shapes)
        mean = coordinates.mean(0)
        _, singular, vectors = np.linalg.svd(coordinates - mean, full_matrices=False)
        modes = min(modes, int(np.count_nonzero(singular > 1e-7)))
        if not modes:
            raise ValueError("Training geometries have no usable shape variation")
        scale = singular[:modes] / np.sqrt(max(1, len(shapes) - 1))
        self.register_buffer("mean", torch.from_numpy(mean))
        self.register_buffer("modes", torch.from_numpy(vectors[:modes].copy()))
        self.register_buffer("scale", torch.from_numpy(scale.astype(np.float32)))
        latents = (coordinates - mean) @ vectors[:modes].T / scale
        self.register_buffer("bounds", torch.from_numpy(np.maximum(np.abs(latents).max(0), 0.01).astype(np.float32)))

    @classmethod
    def from_weights(cls, state):
        basis = cls.__new__(cls)
        nn.Module.__init__(basis)
        for name in ("mean", "modes", "scale", "bounds"):
            basis.register_buffer(name, state[name])
        return basis

    @staticmethod
    def geometry_coordinates(shapes):
        return np.concatenate((shapes.mean(1), np.sqrt(np.maximum((shapes[:, 0] - shapes[:, 1]) / 2, 0))), axis=1)

    def encode(self, shapes):
        coordinates = torch.cat((shapes.mean(1), ((shapes[:, 0] - shapes[:, 1]) / 2).clamp_min(0).sqrt()), dim=-1)
        return (coordinates - self.mean) @ self.modes.T / self.scale

    def forward(self, latents):
        coordinates = (latents * self.scale) @ self.modes + self.mean
        camber, width_root = coordinates.split(POINTS_PER_SURFACE, dim=-1)
        width = width_root.clamp_min(0).square()
        width = torch.cat((torch.zeros_like(width[..., :1]), width[..., 1:]), dim=-1)
        return torch.stack((camber + width, camber - width), dim=-2)


class Inverse(nn.Module):
    def __init__(self, condition_count, output_count, mode_count):
        super().__init__()
        self.mode_count = mode_count
        self.mapping = nn.Sequential(nn.Linear(condition_count + output_count, 128), nn.SiLU(),
                                     nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, HEADS * mode_count))

    def forward(self, targets, conditions, bounds):
        raw = self.mapping(torch.cat((targets, conditions), dim=-1))
        return raw.reshape(-1, HEADS, self.mode_count).tanh() * bounds


def normalized(values, indices):
    train = values[indices]
    mean = train.mean(0, dtype=np.float64).astype(np.float32)
    scale = train.std(0, dtype=np.float64).astype(np.float32)
    scale = np.where(scale < 1e-8 * np.maximum(np.abs(mean), 1), 1, scale)
    return (values - mean) / scale, mean, scale


def chunks(indices, size):
    for start in range(0, len(indices), size):
        yield indices[start:start + size]


def optimize(model, train_batches, valid_batches, loss_for, epochs, label):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00008)
    best_loss, history, best_weights = float("inf"), [], None
    for epoch in range(epochs):
        model.train()
        train_count, train_sum = 0, 0.
        for indices in train_batches():
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(indices)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
            train_count += len(indices)
            train_sum += loss.detach().item() * len(indices)
        schedule.step()
        model.eval()
        with torch.no_grad():
            valid = sum(loss_for(indices).item() * len(indices) for indices in valid_batches())
            valid /= valid_batches.count
        if valid < best_loss:
            best_loss, best_weights = valid, copy_weights(model)
        history.append({"epoch": epoch + 1, "train": train_sum / train_count, "validation": valid})
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            print(f"{label} {epoch + 1}/{epochs}, validation loss {valid:.6f}", flush=True)
    if best_weights is None:
        raise RuntimeError(f"{label} did not produce finite validation weights")
    model.load_state_dict(best_weights)
    return history


@dataclass
class ValidationBatches:
    indices: torch.Tensor
    size: int

    @property
    def count(self):
        return len(self.indices)

    def __call__(self):
        return chunks(self.indices, self.size)


def aero_errors(error, names):
    return {name: {"mae": float(np.abs(error[:, i]).mean()),
                   "rmse": float(np.sqrt(np.square(error[:, i]).mean())),
                   "bias": float(error[:, i].mean())} for i, name in enumerate(names)}


def conditions_only_ridge(conditions, outcomes, train, test):
    n_conditions = conditions.shape[1]
    outer = conditions[:, :, None] * conditions[:, None, :]
    r, c = np.triu_indices(n_conditions)
    features = np.column_stack((np.ones(len(conditions)), conditions, outer[:, r, c])).astype(np.float64)
    matrix = features[train]
    penalty = np.eye(matrix.shape[1]) * .01
    penalty[0, 0] = 0
    coefficients = np.linalg.solve(matrix.T @ matrix + penalty, matrix.T @ outcomes[train])
    return features[test] @ coefficients


def nearest_distance(queries, references, batch_size=128):
    return torch.cat([torch.cdist(q, references).amin(dim=1) for q in chunks(queries, batch_size)])


def project_to_shape_support(proposed, references, radius):
    """Interpolate outlying proposals toward their closest archived geometry."""
    flat = proposed.flatten(1)
    original_distance, matches = torch.cdist(flat, references).min(1)
    anchors = references[matches]
    weight = torch.where(original_distance > radius, (.95 * radius) / original_distance.clamp_min(1e-10), 1.)
    projected = anchors + weight[:, None] * (flat - anchors)
    return projected.reshape_as(proposed), original_distance, weight


def training_run(args, *, data=None, folds=None, print_report=True):
    if min(args.forward_epochs, args.inverse_epochs, args.batch_size, args.modes) < 1:
        raise ValueError("Epochs, batch size, and modes must be positive")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    dataset_sha = sha256(args.dataset)
    declared_sha = (manifest.get("npz_sha256") or manifest.get("dataset_sha256")
                    or manifest.get("output_sha256") or manifest.get("normalized_npz", {}).get("sha256"))
    if declared_sha and dataset_sha.lower() != declared_sha.lower():
        raise ValueError("The dataset does not match its manifest checksum")
    data = Dataset.load(args.dataset) if data is None else data
    folds = split_groups(data.groups, args.seed) if folds is None else folds
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "report.json").exists() or (args.output / "model.pt").exists():
        raise ValueError("Output directory already holds a completed run. Choose a new directory.")
    start = time.perf_counter()
    train = folds["train"]
    conditions, c_mean, c_scale = normalized(data.conditions, train)
    y_raw = data.outputs.copy()
    log_columns = [i for i, name in enumerate(data.output_names) if name.lower().replace("_", "") in {"cd", "dragcoefficient"}]
    if log_columns:
        if np.any(y_raw[:, log_columns] <= 0):
            raise ValueError("Drag coefficient must be positive for its log transform")
        y_raw[:, log_columns] = np.log(y_raw[:, log_columns])
    labels, y_mean, y_scale = normalized(y_raw, train)
    create = lambda x: torch.as_tensor(x, device=device)
    geometry, index = create(data.shapes), create(data.geometry_index)
    c, y = create(conditions), create(labels)
    train_i, val_i, test_i = (create(folds[k]) for k in ("train", "validation", "test"))
    train_geometries = np.unique(data.geometry_index[train])
    basis = ShapeBasis(data.shapes[train_geometries], args.modes).to(device)
    c_count, y_count = c.shape[1], y.shape[1]
    forward = PointNet(c_count, y_count).to(device)
    inverse = Inverse(c_count, y_count, len(basis.bounds)).to(device)
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)

    def train_batches():
        order = torch.randperm(len(train_i), generator=generator, device=device)
        return chunks(train_i[order], args.batch_size)

    valid_batches = ValidationBatches(val_i, args.batch_size)
    split_records = {k: {"cases": len(v), "groups": np.unique(data.groups[v]).tolist()} for k, v in folds.items()}
    write_json(args.output / "splits.json", split_records)
    print(f"Training {len(data.shapes):,} shapes and {len(c):,} cases on {device}", flush=True)

    def forward_loss(i):
        return nn.functional.smooth_l1_loss(forward(geometry[index[i]], c[i]), y[i])

    histories = {"forward": optimize(forward, train_batches, valid_batches, forward_loss, args.forward_epochs, "PointNet")}
    frozen_weights = copy_weights(forward)
    save_weights(args.output / "forward.pt", frozen_weights)
    forward.eval().requires_grad_(False)
    shape_targets = basis.encode(geometry)

    def predict_proposals(i, mapper):
        latents = mapper(y[i], c[i], basis.bounds)
        proposed = basis(latents)
        predicted = forward(proposed.flatten(0, 1), c[i].repeat_interleave(HEADS, dim=0))
        return latents, proposed, predicted.reshape(len(i), HEADS, -1)

    def inverse_supervised(i):
        proposal = inverse(y[i], c[i], basis.bounds)
        geometry_loss = (proposal - shape_targets[index[i], None]).square().mean(2)
        return (geometry_loss.min(1).values + .05 * geometry_loss.mean(1)).mean()

    warmup = max(1, args.inverse_epochs // 2)
    histories["inverse_supervised"] = optimize(inverse, train_batches, valid_batches, inverse_supervised, warmup, "Inverse initialization")
    inverse_baseline = Inverse(c_count, y_count, len(basis.bounds)).to(device)
    inverse_baseline.load_state_dict(copy_weights(inverse))
    inverse_baseline.eval()

    def inverse_tandem(i):
        latents, _, predicted = predict_proposals(i, inverse)
        response = nn.functional.smooth_l1_loss(predicted, y[i, None].expand_as(predicted), reduction="none").mean(2)
        shape_error = (latents - shape_targets[index[i], None]).square().mean(2)
        smooth_anchor = .03 * shape_error.min(1).values
        return (response.min(1).values + .25 * response.mean(1) + smooth_anchor).mean()

    histories["inverse_tandem"] = optimize(inverse, train_batches, valid_batches, inverse_tandem, args.inverse_epochs, "Frozen-forward tandem")
    if any(not torch.equal(frozen_weights[name], value) for name, value in copy_weights(forward).items()):
        raise RuntimeError("Forward checkpoint changed during inverse training")

    def physical(values):
        result = values.detach().cpu().numpy() * y_scale + y_mean
        result[..., log_columns] = np.exp(result[..., log_columns])
        return result

    with torch.no_grad():
        def evaluate(indices):
            return torch.cat([forward(geometry[index[i]], c[i]) for i in chunks(indices, args.batch_size)])

        test_pred, val_pred = evaluate(test_i), evaluate(val_i)
        test_actual = data.outputs[folds["test"]]
        test_error = physical(test_pred) - test_actual
        val_error = np.abs(physical(val_pred) - data.outputs[folds["validation"]])
        q90 = np.quantile(val_error, .9, axis=0)
        training_shapes = geometry[create(train_geometries)]
        val_geometries = geometry[create(np.unique(data.geometry_index[folds["validation"]]))]
        shape_ref = training_shapes.flatten(1)
        shape_cut = max(1e-5, float(torch.quantile(nearest_distance(val_geometries.flatten(1), shape_ref), .95)))
        joint_ref = torch.cat((c[train_i], y[train_i]), dim=1)
        valid_joint = torch.cat((c[val_i], y[val_i]), dim=1)
        joint_cut = max(.01, float(torch.quantile(nearest_distance(valid_joint, joint_ref), .95)))
        condition_cut = max(.001, float(torch.quantile(nearest_distance(c[val_i], c[train_i]), .95)))
        inverse_metrics = {}
        for label, mapper in (("supervised", inverse_baseline), ("tandem", inverse)):
            shapes_all, response_all = [], []
            for i in chunks(test_i, args.batch_size):
                _, proposed, predicted = predict_proposals(i, mapper)
                delta = (predicted - y[i, None]).square().mean(2)
                shape_d = nearest_distance(proposed.flatten(0, 1).flatten(1), shape_ref).reshape(len(i), HEADS)
                shape_ok = shape_d <= shape_cut
                rank = delta.masked_fill(~shape_ok, float("inf"))
                choice = rank.argmin(1)
                row = torch.arange(len(i), device=device)
                fallback = delta.argmin(1)
                choice = torch.where(shape_ok.any(1), choice, fallback)
                shapes_all.append(proposed[row, choice])
                response_all.append(predicted[row, choice])
            shapes_test, response_test = torch.cat(shapes_all), torch.cat(response_all)
            distances = nearest_distance(shapes_test.flatten(1), shape_ref)
            inverse_metrics[label] = {
                "forward_proxy_target_error": aero_errors(physical(response_test) - test_actual, data.output_names),
                "mean_normalized_proxy_error": float((response_test - y[test_i]).square().mean().sqrt()),
                "noncrossing": int(((shapes_test[:, 0] - shapes_test[:, 1]) >= 0).all(1).sum()),
                "shape_support_cases": int((distances <= shape_cut).sum()),
                "heldout_archive_replay": archive_replay(data, folds["test"], shapes_test.cpu().numpy()),
            }

    meta = {
        "format": FORMAT, "dataset_sha256": dataset_sha, "dataset_manifest_sha256": sha256(args.manifest),
        "source_manifest": manifest, "condition_names": data.condition_names, "output_names": data.output_names,
        "condition_min": data.conditions[train].min(0).tolist(), "condition_max": data.conditions[train].max(0).tolist(),
        "output_min": data.outputs[train].min(0).tolist(), "output_max": data.outputs[train].max(0).tolist(),
        "condition_mean": c_mean.tolist(), "condition_scale": c_scale.tolist(),
        "output_mean": y_mean.tolist(), "output_scale": y_scale.tolist(), "log_columns": log_columns,
        "modes": len(basis.bounds), "q90_absolute_error": q90.tolist(), "shape_support_distance": shape_cut,
        "joint_support_distance": joint_cut, "condition_support_distance": condition_cut,
        "seed": args.seed, "device": str(device), "torch_version": str(torch.__version__),
    }
    retained = {"forward": frozen_weights, "inverse": copy_weights(inverse),
                "inverse_supervised": copy_weights(inverse_baseline), "basis": copy_weights(basis),
                "shape_reference": shape_ref.cpu(), "joint_reference": joint_ref.cpu()}
    save_weights(args.output / "model.pt", retained)
    write_json(args.output / "model.json", meta)
    report = {
        "format": FORMAT, "seconds": time.perf_counter() - start, "case_count": len(c),
        "distinct_geometries": len(data.shapes), "fold_counts": {k: [v["cases"], len(v["groups"])] for k, v in split_records.items()},
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "forward_test": aero_errors(test_error, data.output_names),
        "training_mean_baseline_test": aero_errors(data.outputs[train].mean(0) - test_actual, data.output_names),
        "conditions_only_ridge_test": aero_errors(
            physical(torch.from_numpy(conditions_only_ridge(conditions, labels, train, folds["test"]))) - test_actual,
            data.output_names
        ),
        "test_error_inside_calibrated_band": {name: float(rate) for name, rate in zip(
            data.output_names, (np.abs(test_error) <= q90).mean(0), strict=True)},
        "inverse_test": inverse_metrics, "forward_frozen_bitwise": True,
        "history": histories, "native_solver_calls": 0, "benchmark_promotion_eligible": False,
        "scope": "2D archive labels only. Generated geometries have no independent physical evaluation.",
    }
    write_json(args.output / "report.json", report)
    if print_report:
        print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2), flush=True)


def archive_replay(data, rows, proposals):
    """Read source labels only after geometry-only retrieval on held-out cases."""
    boards = defaultdict(list)
    for i, record in enumerate(data.conditions[rows]):
        boards[record.tobytes()].append(i)
    residuals = []
    for board in boards.values():
        if len(board) < 2:
            continue
        board = np.asarray(board)
        record_ids = rows[board]
        gids = data.geometry_index[record_ids]
        if len(np.unique(gids)) < 2:
            continue
        reference = data.shapes[gids].reshape(len(board), -1)
        goals = proposals[board].reshape(len(board), -1)
        for i, goal in enumerate(goals):
            distance = np.square(reference - goal).mean(1)
            distance[gids == gids[i]] = np.inf
            nearest = int(distance.argmin())
            residuals.append(data.outputs[record_ids[nearest]] - data.outputs[record_ids[i]])
    return {"cases_with_an_alternative_at_exact_conditions": len(residuals),
            "source_label_error": aero_errors(np.asarray(residuals), data.output_names) if residuals else None,
            "scope": "Recorded distinct airfoil nearest to proposed geometry. Source labels score the retrieved airfoil only."}


def by_names(payload, names, label):
    if not isinstance(payload, dict) or set(payload) != set(names):
        raise ValueError(f"Expected exactly these {label}: {', '.join(names)}")
    if any(type(payload[name]) not in (int, float) or not np.isfinite(payload[name]) for name in names):
        raise ValueError(f"Every {label} must be a finite number")
    return torch.tensor([payload[name] for name in names], dtype=torch.float32)


def standardize(vector, meta, kind):
    return (vector - torch.tensor(meta[kind + "_mean"])) / torch.tensor(meta[kind + "_scale"])


def assert_inside(vector, meta, kind, names):
    if not torch.isfinite(vector).all():
        raise ValueError(f"Nonfinite {kind} supplied or estimated")
    lower = torch.tensor(meta[kind + "_min"])
    upper = torch.tensor(meta[kind + "_max"])
    tolerance = 1e-6 * torch.maximum(torch.ones_like(upper), torch.maximum(lower.abs(), upper.abs()))
    rejected = (vector < lower - tolerance) | (vector > upper + tolerance)
    if torch.any(rejected):
        details = ", ".join(f"{name} [{lo:.6g}, {hi:.6g}]" for name, lo, hi, miss in
                            zip(names, lower, upper, rejected, strict=True) if miss)
        raise ValueError(f"Outside the training {kind} range for {details}")


def profile_from_file(path):
    coords = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        words = line.split()
        if len(words) != 2:
            continue
        try:
            coords.append([float(word) for word in words])
        except ValueError:
            continue
    coordinates = np.asarray(coords)
    if coordinates.ndim != 2 or len(coordinates) < 24 or not np.isfinite(coordinates).all():
        raise ValueError("Expected a finite Selig-format section ordered from trailing edge to leading edge and back")
    leading = int(coordinates[:, 0].argmin())
    first, second = coordinates[leading::-1], coordinates[leading:]
    if min(len(first), len(second)) < 12:
        raise ValueError("Missing one surface in the Selig coordinate file")
    if any(np.any(np.diff(surface[:, 0]) < -2e-6) or abs(surface[0, 0]) > 1e-4
           or abs(surface[-1, 0] - 1) > 1e-4 for surface in (first, second)):
        raise ValueError("Expected both surfaces to be chord-aligned and span normalized x/c from 0 to 1")
    grid = cosine_grid()
    profiles = np.asarray([np.interp(grid, surface[:, 0], surface[:, 1]) for surface in (first, second)], dtype=np.float32)
    if profiles[0].sum() < profiles[1].sum():
        profiles = profiles[::-1].copy()
    if np.any(profiles[0] < profiles[1] - 2e-6):
        raise ValueError("The supplied section surfaces cross")
    return torch.from_numpy(profiles)


def output_values(vector, meta):
    raw = vector * torch.tensor(meta["output_scale"]) + torch.tensor(meta["output_mean"])
    raw = raw.clone()
    raw[..., meta["log_columns"]] = raw[..., meta["log_columns"]].exp()
    return dict(zip(meta["output_names"], raw.tolist(), strict=True))


def write_profile(path, surfaces):
    x = cosine_grid()
    lines = [path.stem]
    for xi, yi in zip(x[::-1], surfaces[0].tolist()[::-1], strict=True):
        lines.append(f"{xi:.8f} {yi:.8f}")
    for xi, yi in zip(x[1:], surfaces[1].tolist()[1:], strict=True):
        lines.append(f"{xi:.8f} {yi:.8f}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


@torch.no_grad()
def inference(args):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    meta = json.loads((args.model_dir / "model.json").read_text(encoding="utf8"))
    if meta["format"] != FORMAT:
        raise ValueError("Unsupported airfoil model metadata")
    state = torch.load(args.model_dir / "model.pt", map_location="cpu", weights_only=True)
    request = json.loads(args.request.read_text(encoding="utf-8-sig"))
    c_names, y_names = meta["condition_names"], meta["output_names"]
    c_raw = by_names(request["conditions"], c_names, "conditions")
    assert_inside(c_raw, meta, "condition", c_names)
    c = standardize(c_raw, meta, "condition")[None]
    condition_refs = state["joint_reference"][:, :len(c_names)]
    if float(nearest_distance(c, condition_refs)) > meta["condition_support_distance"] + 1e-5:
        raise ValueError("The condition combination is outside calibrated training support")
    forward = PointNet(len(c_names), len(y_names)).eval()
    forward.load_state_dict(state["forward"])
    shape_refs, shape_cut = state["shape_reference"], meta["shape_support_distance"]
    receipt = {"conditions": request["conditions"], "evidence": "2D surrogate proposal",
               "native_solver_calls": 0, "benchmark_promotion_eligible": False,
               "validation_p90_absolute_error": dict(zip(y_names, meta["q90_absolute_error"], strict=True))}
    if args.command == "predict":
        location = Path(request["airfoil"])
        if not location.is_absolute():
            location = args.request.parent / location
        shape = profile_from_file(location)[None]
        distance = float(nearest_distance(shape.flatten(1), shape_refs))
        if distance > shape_cut:
            raise ValueError("Airfoil geometry is outside the calibrated shape neighborhood")
        predicted = output_values(forward(shape, c)[0], meta)
        assert_inside(torch.tensor(list(predicted.values())), meta, "output", y_names)
        receipt.update(predicted=predicted, shape_distance=distance, airfoil=str(location))
    else:
        y_raw = by_names(request["targets"], y_names, "targets")
        assert_inside(y_raw, meta, "output", y_names)
        target = y_raw.clone()
        target[meta["log_columns"]] = target[meta["log_columns"]].log()
        y = standardize(target, meta, "output")[None]
        if float(nearest_distance(torch.cat((c, y), dim=1), state["joint_reference"])) > meta["joint_support_distance"]:
            raise ValueError("The aerodynamic target and conditions jointly fall outside training support")
        basis = ShapeBasis.from_weights(state["basis"])
        inverse = Inverse(len(c_names), len(y_names), meta["modes"]).eval()
        inverse.load_state_dict(state["inverse"] if args.method == "tandem" else state["inverse_supervised"])
        raw_candidates = basis(inverse(y, c, basis.bounds))[0]
        candidates, raw_distances, interpolation = project_to_shape_support(raw_candidates, shape_refs, shape_cut)
        estimates = forward(candidates, c.expand(HEADS, -1))
        distances = nearest_distance(candidates.flatten(1), shape_refs)
        order = (estimates - y).square().mean(1).argsort()
        receipt.update(targets=request["targets"], method=args.method, proposals=[])
        for i in order.tolist():
            if distances[i] > shape_cut:
                continue
            predicted = output_values(estimates[i], meta)
            try:
                assert_inside(torch.tensor(list(predicted.values())), meta, "output", y_names)
            except ValueError:
                continue
            proposal = {"predicted": predicted, "shape_distance": float(distances[i]),
                        "original_shape_distance": float(raw_distances[i]),
                        "inverse_shape_retained_fraction": float(interpolation[i]),
                        "target_residual": {name: predicted[name] - request["targets"][name] for name in y_names},
                        "max_thickness_over_chord": float((candidates[i, 0] - candidates[i, 1]).max())}
            if args.output:
                args.output.mkdir(exist_ok=True, parents=True)
                name = args.output / f"airfoil-{i + 1}.dat"
                write_profile(name, candidates[i])
                proposal["airfoil_file"] = str(name)
            receipt["proposals"].append(proposal)
        if not receipt["proposals"]:
            raise ValueError("All proposals exceeded the calibrated geometry support or training response range")
        if args.output:
            write_json(args.output / "proposals.json", receipt)
    print(json.dumps(receipt, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Train on a versioned geometry-and-polar dataset")
    train_parser.add_argument("--dataset", type=Path, required=True)
    train_parser.add_argument("--manifest", type=Path, required=True)
    train_parser.add_argument("--output", type=Path, required=True)
    train_parser.add_argument("--forward-epochs", type=int, default=45)
    train_parser.add_argument("--inverse-epochs", type=int, default=30)
    train_parser.add_argument("--batch-size", type=int, default=256)
    train_parser.add_argument("--modes", type=int, default=12)
    train_parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    train_parser.add_argument("--seed", type=int, default=71)
    for command in ("predict", "propose"):
        subparser = commands.add_parser(command, help=f"{command.capitalize()} airfoil sections with trained weights")
        subparser.add_argument("--model-dir", type=Path, required=True)
        subparser.add_argument("--request", type=Path, required=True)
        if command == "propose":
            subparser.add_argument("--output", type=Path)
            subparser.add_argument("--method", choices=["tandem", "supervised"], default="tandem")
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            training_run(args)
        else:
            inference(args)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
