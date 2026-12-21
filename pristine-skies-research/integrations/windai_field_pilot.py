"""Run a bounded, shape-held-out Wind AI Bench field prediction pilot."""

from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np

from ps.core import ROOT, digest, save
from .airfoil_data_subsonic import ALPHA, MACH, PinnedRangeFile, SOURCE_DOI, SOURCE_ETAG


STORE = Path("D:/PAVANA-Archive/Research/WindAI-field-pilot")
SEAGATE_VOLUME = "\\\\?\\Volume{0187bef6-0000-0000-0000-100000000000}\\"
REPORT = ROOT / "artifacts/airfoil_tandem/windai-paper-method/field-pilot.json"
BRANCH = "turb_model/Re03000000"
FIELDS = ("rho", "rho_u", "rho_v", "e", "omega")
AUTHOR_CODE = "https://github.com/OllieS-PhD/Benchmark_Aerofoils/tree/522dca106c522824c5770f350d44912d9aaf2cb8"
TRAIN_SHAPE, TEST_SHAPE = 663, 1770
TRAIN_ANGLES = tuple(range(-4, 20))
TRANSFER_LIMIT = 250 * 1024**2
SEED = 71
TRAIN_FLUID_PER_ANGLE = 2048
EPOCHS = 12


def checked_store():
    name = ctypes.create_unicode_buffer(1024)
    mount = STORE.anchor
    if not ctypes.windll.kernel32.GetVolumeNameForVolumeMountPointW(mount, name, len(name)):
        raise OSError("Seagate volume is unavailable")
    if name.value.casefold() != SEAGATE_VOLUME.casefold():
        raise ValueError("The Wind AI field cache requires the registered Seagate volume")
    if shutil.disk_usage(mount).free < 1024**3:
        raise OSError("Less than 1 GiB of space on the Seagate volume")
    STORE.mkdir(parents=True, exist_ok=True)


def load_shape(source, shape):
    path = STORE / f"turb-re3m-{shape:04d}.npz"
    receipt = path.with_suffix(".json")
    if path.exists() and receipt.exists():
        cached = json.loads(receipt.read_bytes())
        expected = {"shape": shape, "etag": SOURCE_ETAG, "branch": BRANCH, "sha256": digest(path)}
        if cached != expected:
            raise ValueError(f"Cached Wind AI field data no longer match the source receipt for {shape:04d}")
        print(f"Reusing verified Wind AI shape {shape:04d}", flush=True)
        return path

    group = source[BRANCH]
    field = group[f"flow_field/{shape:04d}"]
    arrays = {}
    length = field["x"].shape[0]
    for name in ("x", "y", *FIELDS):
        data = field[name]
        if data.shape != (length, len(ALPHA)) or data.dtype != np.dtype("float64"):
            raise ValueError(f"Unexpected shape or dtype for Wind AI field {name}")
        arrays[name] = data[...]
    arrays["alpha"] = group["alpha"][...]
    if not np.array_equal(arrays["alpha"], ALPHA):
        raise ValueError("The Wind AI angle-of-attack schedule changed")
    arrays["landmarks"] = source["shape/landmarks"][shape, ...]
    arrays["cl"] = group["C_l"][shape, ...]
    arrays["cd"] = group["C_d"][shape, ...]
    if arrays["landmarks"].shape != (1001, 2) or not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError(f"Malformed Wind AI field data for shape {shape:04d}")
    pending = path.with_suffix(".pending")
    with pending.open("wb") as out:
        np.savez(out, **arrays)
    pending.replace(path)
    save(receipt, {"shape": shape, "etag": SOURCE_ETAG, "branch": BRANCH, "sha256": digest(path)})
    print(f"Saved verified Wind AI shape {shape:04d}", flush=True)
    return path


def prepare(path, *, training):
    import shapely

    rng = np.random.default_rng(SEED)
    chunks = []
    angles = TRAIN_ANGLES if training else tuple(ALPHA.astype(int))
    with np.load(path, allow_pickle=False) as sample:
        arrays = {name: sample[name] for name in ("x", "y", *FIELDS)}
        polygon = shapely.Polygon(sample["landmarks"])
        if not polygon.is_valid:
            raise ValueError(f"Wind AI landmarks do not define a valid polygon in {path.name}")
        buffer = polygon.buffer(3.5e-6)
        shapely.prepare(buffer)
        for angle in angles:
            column = angle + 4
            x, y = arrays["x"][:, column], arrays["y"][:, column]
            domain = (x - 0.5) ** 2 + y**2 <= 0.7**2
            rows = np.flatnonzero(domain)
            points = shapely.points(x[rows], y[rows])
            surface = shapely.contains(buffer, points)
            if not surface.any() or surface.all():
                raise ValueError(f"Wind AI surface mask failed at {angle} degrees in {path.name}")
            if training:
                fluid_rows = np.flatnonzero(~surface)
                keep = np.concatenate((np.flatnonzero(surface),
                                       rng.choice(fluid_rows, min(TRAIN_FLUID_PER_ANGLE, len(fluid_rows)), replace=False)))
                rows, points, surface = rows[keep], points[keep], surface[keep]
            distance = shapely.distance(polygon, points)
            radians = math.radians(angle)
            shape = np.column_stack((x[rows], y[rows],
                                     np.full(len(rows), MACH * math.cos(radians)),
                                     np.full(len(rows), MACH * math.sin(radians)), -distance))
            values = np.column_stack([arrays[name][rows, column] for name in FIELDS])
            chunks.append((shape, values.astype(np.float32), surface,
                           np.full(len(rows), column, dtype=np.uint8)))
    return tuple(np.concatenate(part) for part in zip(*chunks, strict=True))


def features(points, variant):
    if variant == "distance_mlp":
        return points
    xy = points[:, :2]
    wall = np.log1p(-100 * points[:, 4:5])
    harmonics = 2 * np.pi * xy[:, :, None] * np.array([1., 2., 4.], dtype=np.float32)
    return np.column_stack((points, wall, np.sin(harmonics).reshape(len(points), -1),
                            np.cos(harmonics).reshape(len(points), -1)))


def metrics(prediction, reference, surface, scale):
    error = (prediction - reference).astype(np.float64)
    result = {}
    for label, mask in (("surface", surface), ("fluid", ~surface)):
        residual = error[mask]
        result[label] = {"nodes": int(len(residual)),
                         "standardized_rmse": float(np.sqrt(np.mean((residual / scale) ** 2))),
                         "source_units_rmse": dict(zip(FIELDS, np.sqrt(np.mean(residual**2, axis=0)).tolist(), strict=True))}
    return result


def author_lift_operator(conditions, surface, cases):
    """Use the author's surface-node triangulation and circulation convention."""
    from scipy.spatial import Delaunay

    operator = []
    for case in range(len(ALPHA)):
        rows = np.flatnonzero((cases == case) & surface & (conditions[:, 0] >= 0))
        points = conditions[rows, :2].astype(np.float64)
        cells = Delaunay(points).simplices
        vertices = points[cells]
        delta_a = vertices[:, 1] - vertices[:, 0]
        delta_b = vertices[:, 2] - vertices[:, 0]
        area = 0.5 * np.abs(delta_a[:, 0] * delta_b[:, 1] - delta_a[:, 1] * delta_b[:, 0])
        weights = np.bincount(cells.ravel(), np.repeat(area, 3), minlength=len(rows))
        operator.append((rows, weights * (2 / (3 * MACH * 340.15))))
    return operator


def lift_errors(operator, omega, cl):
    values = np.array([np.dot(weights, omega[rows]) for rows, weights in operator])
    residual = values - cl
    return {"author_code_case_average_absolute_error": float(np.mean(np.abs(residual))),
            "aggregate_rmse": float(np.sqrt(np.mean(residual**2))),
            "cases": int(len(residual)), "predicted_cl": values.tolist(), "source_cl": cl.tolist()}


def fit(train, test, variant, operator, cl):
    import torch
    from torch import nn

    torch.manual_seed(SEED)
    started = time.monotonic()
    x, y, surface, _ = train
    xx = features(x, variant).astype(np.float32, copy=False)
    x_mean, x_scale = xx.mean(axis=0), np.maximum(xx.std(axis=0), 1e-7)
    y_mean, y_scale = y.mean(axis=0), np.maximum(y.std(axis=0), 1e-7)
    train_x = torch.from_numpy((xx - x_mean) / x_scale)
    train_y = torch.from_numpy((y - y_mean) / y_scale)
    train_surface = torch.from_numpy(surface)
    model = nn.Sequential(nn.Linear(xx.shape[1], 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                          nn.Linear(64, len(FIELDS)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(EPOCHS):
        for rows in torch.randperm(len(train_x)).split(1024):
            squared = (model(train_x[rows]) - train_y[rows]).square().mean(dim=1)
            mask = train_surface[rows]
            loss = squared.masked_select(mask).sum() / mask.sum().clamp(min=1)
            loss = loss + squared.masked_select(~mask).sum() / (~mask).sum().clamp(min=1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    path = STORE / f"{variant}.pt"
    torch.save({"weights": model.state_dict(), "x_mean": torch.from_numpy(x_mean), "x_scale": torch.from_numpy(x_scale),
                "y_mean": torch.from_numpy(y_mean), "y_scale": torch.from_numpy(y_scale)}, path)
    with torch.inference_mode():
        model.eval()
        xx = features(test[0], variant).astype(np.float32, copy=False)
        test_x = torch.from_numpy((xx - x_mean) / x_scale)
        prediction = torch.cat([model(batch) for batch in test_x.split(8192)]).numpy() * y_scale + y_mean
    return {"weights_path": str(path), "weights_sha256": digest(path), "wall_seconds": time.monotonic() - started,
            "metrics": metrics(prediction, test[1], test[2], y_scale),
            "author_panel_lift": lift_errors(operator, prediction[:, -1], cl),
            "training_mean_baseline": metrics(y_mean, test[1], test[2], y_scale)}


def main():
    import h5py
    import torch

    torch.set_num_threads(1)
    checked_store()
    with PinnedRangeFile(limit_bytes=TRANSFER_LIMIT) as remote, h5py.File(remote, "r") as source:
        paths = [load_shape(source, shape) for shape in (TRAIN_SHAPE, TEST_SHAPE)]
        received = {"bytes": remote.downloaded_bytes, "requests": remote.request_count, "limit_bytes": TRANSFER_LIMIT}
    print(f"Wind AI raw field shards verified on Seagate, {received['bytes']} bytes received", flush=True)
    train, test = prepare(paths[0], training=True), prepare(paths[1], training=False)
    operator = author_lift_operator(test[0], test[2], test[3])
    with np.load(paths[1], allow_pickle=False) as field:
        cl = field["cl"]
    variants = {name: fit(train, test, name, operator, cl) for name in ("distance_mlp", "wall_fourier_mlp")}
    save(REPORT, {"scope": "One training shape and one author-cohort held-out shape. No author-table claim.",
                  "source_doi": SOURCE_DOI, "source_etag": SOURCE_ETAG, "branch": BRANCH, "author_code": AUTHOR_CODE,
                  "train_shapes": [TRAIN_SHAPE], "test_shapes": [TEST_SHAPE], "train_angles_deg": list(TRAIN_ANGLES),
                  "test_angles_deg": ALPHA.tolist(), "training_nodes": len(train[0]), "test_nodes": len(test[0]),
                  "field_shards": [{"file": str(path), "sha256": digest(path)} for path in paths],
                  "surface_buffer_chord": 3.5e-6, "crop_radius_chord": 0.7, "training_seed": SEED,
                  "training_fluid_nodes_per_angle_max": TRAIN_FLUID_PER_ANGLE, "training_epochs": EPOCHS,
                  "transfer": received, "variants": variants, "no_solver_jobs_submitted": True,
                  "panel_ground_truth_vorticity_control": lift_errors(operator, test[1][:, -1], cl),
                  "author_benchmark_passed": False,
                  "comparison_scope": "Both variants use the same sampled training nodes and full cropped test mesh. The paper labels the average casewise absolute lift error RMSE. This receipt includes that score and aggregate RMSE."})
    for name, result in variants.items():
        print(name, {region: score["standardized_rmse"] for region, score in result["metrics"].items()})


if __name__ == "__main__":
    main()
