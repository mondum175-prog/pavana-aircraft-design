"""Register verified Wind AI Bench HAM2D wall pressures on a fixed section grid."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .airfoil_data_subsonic import (
    ALPHA, MACH, SOURCE_DOI, SOURCE_ETAG, SOURCE_LICENSE, SOURCE_URL,
    sample_shape, shape_group,
)
from .windai_field_pilot import BRANCH, STORE
from .windai_pressure_lift import GAMMA, WALL_BUFFER


# Fixed retrospective pilot across 12 source geometries and five archived incidences.
SHAPES = (506, 663, 1282, 1326, 1576, 1721, 1770, 1781, 1792, 1803, 1814, 1829)
ANGLES = (-2, 0, 2, 4, 6)
REYNOLDS = 3_000_000
FEATURE_X = np.linspace(0.1, 0.9, 9)
SURFACE_X = np.linspace(0.025, 0.975, 48)
SURFACES = ("upper", "lower")
CONSERVATIVE = ("rho", "rho_u", "rho_v", "e")
QOI_NAMES = ("cl", "cd")
FEATURE_NAMES = ("alpha_deg", *[f"camber_xc_{value:.1f}" for value in FEATURE_X],
                 *[f"thickness_xc_{value:.1f}" for value in FEATURE_X])


def _verified_shard(store, shape):
    path = store / f"turb-re3m-{shape:04d}.npz"
    receipt = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    # Verify and unpack the same bytes, reading at most one cached shard from disk at a time.
    raw = path.read_bytes()
    expected = {"shape": shape, "etag": SOURCE_ETAG, "branch": BRANCH, "sha256": hashlib.sha256(raw).hexdigest()}
    if receipt != expected:
        raise ValueError(f"Wind AI shard {shape:04d} differs from its pinned cache receipt")
    return path, io.BytesIO(raw), receipt


def _matrix_columns(sample, name, columns, dimensions=None):
    array = sample[name]
    if array.ndim != 2 or array.shape[1] != len(ALPHA) or array.dtype != np.dtype("float64"):
        raise ValueError(f"Unexpected Wind AI {name} field shape or dtype")
    if dimensions is not None and array.shape != dimensions:
        raise ValueError(f"Wind AI field {name} does not match its mesh")
    return array[:, columns], array.shape


def _segments(surface):
    # Interior geometry in the same normalized chord frame as the native flow mesh.
    first = surface[:-1]
    direction = surface[1:] - first
    squared_length = np.sum(direction ** 2, axis=1)
    if np.any(direction[:, 0] <= 0):
        raise ValueError("Wind AI interior wall is not ordered by chord coordinate")
    return first, direction, squared_length


def _wall_groups(points, surfaces):
    native_x = points[:, 0]
    distances = []
    for first, delta, squared_length in surfaces:
        index = np.clip(np.searchsorted(first[:, 0], native_x, side="right") - 1, 0, len(first) - 1)
        offset = points - first[index]
        line = delta[index]
        fraction = np.clip(np.sum(offset * line, axis=1) / squared_length[index], 0.0, 1.0)
        distances.append(np.linalg.norm(offset - fraction[:, None] * line, axis=1))
    distances = np.asarray(distances)
    closest = np.argmin(distances, axis=0)
    return tuple(np.flatnonzero((closest == branch) & (distances[branch] <= WALL_BUFFER))
                 for branch in range(len(surfaces)))


def _wall_rows(x, y, landmarks):
    mid = len(landmarks) // 2
    bounds = (0.01, 0.99)
    branches = (landmarks[mid:], landmarks[:mid + 1][::-1])
    # Remove near-LE/TE turns outside the registration interval and keep a bracket.
    surfaces = [_segments(branch[(branch[:, 0] > 0.002) & (branch[:, 0] < 0.998)])
                for branch in branches]
    rows = np.flatnonzero((x >= bounds[0]) & (x <= bounds[1]))
    result = []
    for side, indices in zip(SURFACES, _wall_groups(np.column_stack((x[rows], y[rows])), surfaces), strict=True):
        native = rows[indices]
        abscissae, unique = np.unique(x[native], return_index=True)
        if len(abscissae) < len(SURFACE_X) or abscissae[0] > SURFACE_X[0] or abscissae[-1] < SURFACE_X[-1]:
            raise ValueError(f"Wind AI {side} wall does not support interpolation on the full chord grid")
        result.append(native[unique])
    return tuple(result)


def _shape_cases(path, raw):
    columns = np.searchsorted(ALPHA, ANGLES)
    with np.load(raw, allow_pickle=False) as sample:
        if not np.array_equal(sample["alpha"], ALPHA):
            raise ValueError(f"Wind AI angle schedule changed in {path.name}")
        landmarks = sample["landmarks"]
        if landmarks.shape != (1001, 2):
            raise ValueError(f"Unexpected Wind AI contour dimensions in {path.name}")
        geometry, _ = sample_shape(landmarks, SURFACE_X)
        profile, _ = sample_shape(landmarks, FEATURE_X)
        if geometry is None or profile is None:
            raise ValueError(f"Invalid normalized Wind AI contour in {path.name}")
        group = shape_group(geometry)
        camber = (profile[0] + profile[1]) / 2.0
        thickness = profile[0] - profile[1]
        x, dimensions = _matrix_columns(sample, "x", columns)
        y, _ = _matrix_columns(sample, "y", columns, dimensions)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"Invalid native mesh coordinates in {path.name}")
        rows = [_wall_rows(x[:, index], y[:, index], landmarks) for index in range(len(ANGLES))]
        wall_values = []
        for name in CONSERVATIVE:
            field, _ = _matrix_columns(sample, name, columns, dimensions)
            wall_values.append([[field[indices, column] for indices in surfaces]
                                for column, surfaces in enumerate(rows)])
        qoi = np.column_stack([sample[name][columns] for name in QOI_NAMES])

    features = np.column_stack((ANGLES, np.broadcast_to(np.r_[camber, thickness], (len(ANGLES), 2 * len(FEATURE_X)))))
    pressures = []
    wall_node_counts = []
    for index, surfaces in enumerate(rows):
        pressure = []
        for side, indices in enumerate(surfaces):
            rho, momentum_x, momentum_y, energy = (field[index][side] for field in wall_values)
            if not np.isfinite(rho).all() or np.any(rho <= 0.0):
                raise ValueError(f"Invalid wall density in {path.name}")
            kinetic = (momentum_x ** 2 + momentum_y ** 2) / (2.0 * rho)
            static = (GAMMA - 1.0) * (energy - kinetic)
            if not np.isfinite(static).all() or np.any(static <= 0.0):
                raise ValueError(f"Invalid wall pressure in {path.name}")
            coefficient = (static - 1.0 / GAMMA) / (0.5 * MACH ** 2)
            pressure.append(np.interp(SURFACE_X, x[indices, index], coefficient))
        pressures.append(np.concatenate(pressure))
        wall_node_counts.append([len(indices) for indices in surfaces])
    if not np.isfinite(qoi).all() or np.any(qoi[:, 1] <= 0.0):
        raise ValueError(f"Invalid source force coefficients in {path.name}")
    return features, np.asarray(pressures), qoi, group, wall_node_counts


def load_cases(store=STORE):
    """Return verified Mach 0.1 HAM2D snapshots for grouped, geometry-held-out ROM replay."""
    store = Path(store)
    inputs, fields, qoi, groups, shards = [], [], [], [], []
    for shape in SHAPES:
        path, raw, receipt = _verified_shard(store, shape)
        with raw:
            features, pressures, outputs, group, counts = _shape_cases(path, raw)
        inputs.append(features)
        fields.append(pressures)
        qoi.append(outputs)
        groups.extend([group] * len(ANGLES))
        shards.append({**receipt, "file": path.name, "geometry_group": group, "wall_nodes_by_angle_and_side": counts})
    if len(set(groups)) < 10:
        raise ValueError("Wind AI pilot requires at least ten distinct geometry groups")

    return {
        "x": np.vstack(inputs),
        "fields": np.vstack(fields),
        "qoi": np.vstack(qoi),
        "groups": np.asarray(groups),
        "field_name": "surface_cp",
        "feature_names": FEATURE_NAMES,
        "qoi_names": QOI_NAMES,
        "surface_x": SURFACE_X.copy(),
        "surface_order": SURFACES,
        "conditions": {"mach": MACH, "reynolds": REYNOLDS, "angle_deg": list(ANGLES), "flow": "fully turbulent, 2-D"},
        "scope": (
            "Public subsonic HAM2D pilot independent of A-71 cruise. Whole-geometry holdout for this "
            "pilot includes some geometries used as holdouts in the source paper. It uses a new cohort "
            "and split. Native CFD solve times were not recorded in the source shards."
        ),
        "sources": {
            "title": "Wind AI Bench 2k airfoils, HAM2D",
            "doi": SOURCE_DOI,
            "source_url": SOURCE_URL,
            "license": SOURCE_LICENSE,
            "etag": SOURCE_ETAG,
            "branch": BRANCH,
            "qoi_names": list(QOI_NAMES),
            "qoi_source": "Separate native archived lift and drag coefficients",
            "feature_order": list(FEATURE_NAMES),
            "field": "Nondimensional static pressure coefficient computed from native conservative variables",
            "field_order": list(SURFACES),
            "field_x_over_c": SURFACE_X.tolist(),
            "wall_normal_offset_over_c": 0.0,
            "max_native_wall_distance_over_c": WALL_BUFFER,
            "registration": "Linearly resampled on normalized chord, with native wall nodes assigned by closest contour segment",
            "shards": shards,
        },
    }

