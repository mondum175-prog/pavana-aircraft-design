"""Drag-only auxiliary sampling with measured trajectory and stratified perturbations."""

from dataclasses import dataclass
import math

import numpy as np


SCHEMA = "pavana-auxiliary-drag-v1"
MAX_FIT_ROWS = 512
MAX_CENTERS = 16
RADII = (.075, .20, .48)


def _coordinates(values, dimensions=None):
    array = np.asarray(values, dtype=float)
    if array.ndim == 1 and array.size == 0 and dimensions is not None:
        array = array.reshape(0, dimensions)
    if array.ndim != 2 or not array.shape[1] or (dimensions is not None and array.shape[1] != dimensions):
        raise ValueError("Normalized design rows must have matching dimensions")
    if not np.isfinite(array).all() or (np.abs(array) > 1 + 1e-12).any():
        raise ValueError("Normalized design coordinates must be finite within [-1, 1]")
    return np.clip(array, -1, 1)


def _observed(x, y, dimensions=None):
    x = _coordinates(x, dimensions)
    y = np.asarray(y, dtype=float)
    if y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError("Provide one finite measured drag value per normalized design")
    return x, y


def _representative_rows(y):
    if len(y) <= MAX_FIT_ROWS:
        return np.arange(len(y))
    recent = range(len(y) - MAX_FIT_ROWS // 4, len(y))
    leaders = np.argsort(y, kind="stable")[:MAX_FIT_ROWS // 4]
    spaced = np.linspace(0, len(y) - 1, MAX_FIT_ROWS, dtype=int)
    return np.array(list(dict.fromkeys((*recent, *leaders, *spaced)))[:MAX_FIT_ROWS])


def _squared_distance(left, right):
    d2 = np.square(left).sum(axis=1)[:, None] + np.square(right).sum(axis=1) - 2 * (left @ right.T)
    return np.maximum(d2, 0)


def _centers(x):
    # Keep the basis small even when SQL provides a complete solver history.
    if len(x) < 8:
        return np.empty((0, x.shape[1])), 1.0
    selected = [int(np.argmin(np.square(x - x.mean(axis=0)).sum(axis=1)))]
    nearest = _squared_distance(x, x[selected]).ravel()
    distances = []
    while len(selected) < min(MAX_CENTERS, len(x) // 4):
        index = int(nearest.argmax())
        if nearest[index] < 1e-10:
            break
        distances.append(float(np.sqrt(nearest[index])))
        selected.append(index)
        np.minimum(nearest, _squared_distance(x, x[[index]]).ravel(), out=nearest)
    return x[selected], max(.18, 1.15 * float(np.median(distances))) if distances else .50


def _features(x, centers, bandwidth):
    left, right = np.triu_indices(x.shape[1], k=1)
    rbf = np.exp(-_squared_distance(x, centers) / (2 * bandwidth**2))
    return np.column_stack((np.ones(len(x)), x, x**2, x[:, left] * x[:, right], rbf))


def _regression(x, y, centers, bandwidth):
    features = _features(x, centers, bandwidth)
    reg = np.full(features.shape[1], max(.002, len(x) * .00035))
    reg[0] = 0
    center = float(np.mean(y))
    coefficients = np.linalg.solve(features.T @ features + np.diag(reg), features.T @ (y - center))
    coefficients[0] += center
    return coefficients


def _calibration(x, y):
    """A spatial holdout avoids testing continuous neighbors in the same geometry cell."""
    if len(x) < 20:
        return None, 0
    cells = np.floor((x + 1) * 3).astype(int)
    _, groups = np.unique(cells, axis=0, return_inverse=True)
    if np.unique(groups).size < 3:
        return None, 0
    for offset in range(5):
        held = groups % 5 == offset
        count = int(held.sum())
        if 4 <= count <= len(x) // 3:
            tx, ty = x[~held], y[~held]
            centers, bandwidth = _centers(tx)
            model = _regression(tx, ty, centers, bandwidth)
            residuals = _features(x[held], centers, bandwidth) @ model - y[held]
            return float(np.sqrt(np.mean(residuals**2))), count
    return None, 0


@dataclass(frozen=True)
class DragModel:
    """Quadratic ridge regression with a compact radial basis over measured designs."""

    dimensions: int
    coefficients: np.ndarray
    centers: np.ndarray
    bandwidth: float
    observed_rows: int
    trained_rows: int
    holdout_rows: int
    holdout_rmse: float | None

    def predict(self, x):
        rows = np.asarray(x, dtype=float)
        single = rows.ndim == 1 and rows.size > 0
        rows = _coordinates(rows[None, :] if single else rows, self.dimensions)
        values = _features(rows, self.centers, self.bandwidth) @ self.coefficients
        return float(values[0]) if single else values

    def as_dict(self):
        return {
            "schema": SCHEMA,
            "dimensions": self.dimensions,
            "coefficients": self.coefficients.tolist(),
            "centers": self.centers.tolist(),
            "bandwidth": self.bandwidth,
            "observed_rows": self.observed_rows,
            "trained_rows": self.trained_rows,
            "holdout_rows": self.holdout_rows,
            "holdout_rmse": self.holdout_rmse,
        }


def fit_drag(x, y):
    """Fit on finite, measured labels in lower-is-better drag units."""
    observed, values = _observed(x, y)
    if not len(values):
        raise ValueError("Drag fitting requires at least one measured design")
    rows = _representative_rows(values)
    training, labels = observed[rows], values[rows]
    centers, bandwidth = _centers(training)
    coefficients = _regression(training, labels, centers, bandwidth)
    error, held = _calibration(training, labels)
    return DragModel(observed.shape[1], coefficients, centers, bandwidth, len(values), len(labels), held, error)


def load_drag(payload):
    """Restore a trusted numerical model without executing serialized code."""
    if (not isinstance(payload, dict) or payload.get("schema") != SCHEMA
            or type(payload.get("dimensions")) is not int or payload["dimensions"] < 1):
        raise ValueError("Unsupported auxiliary drag model schema")
    dimensions = payload["dimensions"]
    centers = _coordinates(payload["centers"], dimensions)
    size = 1 + 2 * dimensions + dimensions * (dimensions - 1) // 2 + len(centers)
    coefficients = np.asarray(payload["coefficients"], dtype=float)
    bandwidth = float(payload["bandwidth"])
    error = payload["holdout_rmse"]
    observed, trained, held = (payload[name] for name in ("observed_rows", "trained_rows", "holdout_rows"))
    if (coefficients.shape != (size,) or not np.isfinite(coefficients).all()
            or not math.isfinite(bandwidth) or bandwidth <= 0
            or any(type(count) is not int for count in (observed, trained, held))
            or not 0 <= held < trained <= (min(observed, MAX_FIT_ROWS) if len(centers) else observed)
            or (held == 0) != (error is None)
            or (error is not None and (type(error) not in (float, int) or not math.isfinite(error) or error < 0))):
        raise ValueError("Invalid coefficients or calibration for auxiliary drag")
    return DragModel(dimensions, coefficients, centers, bandwidth, observed, trained, held, error)


def _latin_hypercube(rng, size, dimensions):
    bins = np.column_stack([rng.permutation(size) for _ in range(dimensions)])
    return (bins + rng.random((size, dimensions))) / size


def _trajectory(x, y, anchor):
    anchors = [] if anchor is None else [anchor]
    if len(y):
        record = y < np.r_[np.inf, np.minimum.accumulate(y)[:-1]]
        for row in x[record][::-1]:
            if not anchors or all(np.linalg.norm(row - point) > .04 for point in anchors):
                anchors.append(row)
            if len(anchors) >= 4:
                break
    return anchors


def _sensitivity(center, predict):
    dims = len(center)
    step = np.eye(dims) * .035
    left, right = np.maximum(-1, center - step), np.minimum(1, center + step)
    col = np.arange(dims)
    magnitude = np.abs((predict(right) - predict(left)) / (right[col, col] - left[col, col]))
    top = float(magnitude.max())
    return np.ones(dims) if top == 0 else .55 + .45 * np.sqrt(magnitude / top)


def _design_keys(values, spacing, bounds):
    return np.clip(np.rint(values / spacing).astype(np.int64), -bounds, bounds)


def _fill_unseen(keys, seen, bounds, count):
    """Handle a crowded, coarse lattice even if the random pool misses its remaining keys."""
    bins = [int(2 * n + 1) for n in bounds]
    # At most len(seen) blocked keys exist in any prefix of the lattice.
    for index in range(min(math.prod(bins), len(seen) + count)):
        if len(keys) == count:
            break
        key = []
        for size, bound in zip(bins, bounds):
            index, digit = divmod(index, size)
            key.append(digit - int(bound))
        key = tuple(key)
        if key not in seen:
            seen.add(key)
            keys.append(key)


def sample_drag(x, y, *, seen, count, seed, quantum, anchor=None, prior=None):
    """Propose unique grid-aligned designs from measured trajectories and global LHS."""
    raw = np.asarray(x, dtype=float)
    dims = raw.shape[1] if raw.ndim == 2 else np.asarray(quantum).size
    if raw.ndim != 2 and anchor is not None:
        dims = np.asarray(anchor).size
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 0:
        raise ValueError("Candidate count must be a nonnegative integer")
    count = int(count)
    x, y = _observed(raw, y, dims)
    if count == 0:
        return np.empty((0, dims))
    spacing = np.broadcast_to(np.asarray(quantum, dtype=float), (dims,))
    if not np.isfinite(spacing).all() or (spacing < 1 / (2**52)).any():
        raise ValueError("Quantum must be finite, positive and resolvable at the normalized bounds")
    bounds = np.floor(1 / spacing + 1e-10).astype(np.int64)
    anchor = None if anchor is None else _coordinates(np.atleast_2d(anchor), dims)[0]
    if not isinstance(seen, (tuple, list, np.ndarray)):
        seen = list(seen)
    known = set(map(tuple, _design_keys(_coordinates(seen, dims), spacing, bounds)))
    known.update(map(tuple, _design_keys(x, spacing, bounds)))

    measured = fit_drag(x, y if prior is None else y - prior.predict(x)) if len(y) else None

    def predict(rows):
        values = np.zeros(len(rows))
        if prior is not None:
            values += prior.predict(rows)
        if measured is not None:
            values += measured.predict(rows)
        return values

    rng = np.random.default_rng(seed)
    global_pool = 2 * _latin_hypercube(rng, max(64, 5 * count), dims) - 1
    pools = [global_pool]
    for center in _trajectory(x, y, anchor):
        sensitivity = _sensitivity(center, predict)
        for radius in RADII:
            low = np.maximum(-1, center - radius * sensitivity)
            high = np.minimum(1, center + radius * sensitivity)
            pools.append(low + (high - low) * _latin_hypercube(rng, max(16, 2 * count), dims))
    candidate_grid = _design_keys(np.vstack(pools), spacing, bounds)
    candidates = {}
    for index, design in enumerate(map(tuple, candidate_grid)):
        if design not in known:
            candidates.setdefault(design, index < len(global_pool))
    if not candidates:
        keys = []
        _fill_unseen(keys, known, bounds, count)
        return np.asarray(keys, dtype=float).reshape(-1, dims) * spacing

    keys = list(candidates)
    points = np.clip(np.asarray(keys, dtype=float) * spacing, -1, 1)
    global_candidate = np.asarray(list(candidates.values()))
    if len(y):
        nearby = _squared_distance(points, x[_representative_rows(y)]).min(axis=1)
    else:
        nearby = np.ones(len(points))
    novelty = np.sqrt(nearby)
    predictions = predict(points)
    spread = float(np.quantile(predictions, .8) - np.quantile(predictions, .2))
    error = measured.holdout_rmse if measured else None
    if error is None and prior is not None:
        error = prior.holdout_rmse
    score_scale = max(error or 0.0, spread, 1e-12)
    drag_rank = predictions + .12 * score_scale * novelty
    available = np.ones(len(points), dtype=bool)
    separation = np.full(len(points), np.inf)
    selected = []
    for step in range(min(count, len(points))):
        if (step + 1) % 5 == 0 and (available & global_candidate).any():
            distance = np.minimum(novelty, separation)
            choice = int(np.argmax(np.where(available & global_candidate, distance, -np.inf)))
        else:
            utility = drag_rank + score_scale * np.maximum(.08 - separation, 0)
            choice = int(np.argmin(np.where(available, utility, np.inf)))
        selected.append(keys[choice])
        available[choice] = False
        np.minimum(separation, np.linalg.norm(points - points[choice], axis=1), out=separation)
    known.update(selected)
    _fill_unseen(selected, known, bounds, count)
    return np.clip(np.asarray(selected, dtype=float).reshape(-1, dims) * spacing, -1, 1)
