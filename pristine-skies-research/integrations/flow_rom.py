"""Nonintrusive reduced-order models for registered steady flow snapshots.

The fit separates the predictor from the state decoder. Both variants use the
same normalized-parameter regression and POD subspace. The nonlinear variant
also learns a quadratic correction to the component the POD subspace misses.
"""

from dataclasses import dataclass

import numpy as np


SCHEMA = "pavana-steady-flow-rom-v1"
MAX_CENTERS = 32


def _matrix(value, label):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or not array.shape[1] or not np.isfinite(array).all():
        raise ValueError(f"{label} must be a finite matrix with one row per case")
    return array


def _scale(array):
    # A constant channel needs no change of units.
    scale = array.std(axis=0)
    return np.where(scale > np.finfo(float).eps, scale, 1.)


def _distance_squared(x, centers):
    value = np.square(x).sum(axis=1)[:, None] + np.square(centers).sum(axis=1) - 2 * (x @ centers.T)
    return np.maximum(value, 0.)


def _spread_centers(x):
    first = int(np.argmin(np.square(x).sum(axis=1)))
    chosen = [first]
    nearest = _distance_squared(x, x[chosen]).ravel()
    gaps = []
    while len(chosen) < min(MAX_CENTERS, len(x)):
        index = int(nearest.argmax())
        if nearest[index] <= 1e-12:
            break
        gaps.append(float(np.sqrt(nearest[index])))
        chosen.append(index)
        np.minimum(nearest, _distance_squared(x, x[[index]]).ravel(), out=nearest)
    bandwidth = max(.3, float(np.median(gaps))) if gaps else 1.
    return x[chosen], bandwidth


def _parameter_features(x, centers, bandwidth):
    radial = np.exp(-_distance_squared(x, centers) / (2 * bandwidth**2))
    return np.column_stack((x, radial))


def _quadratic_features(coefficients):
    left, right = np.triu_indices(coefficients.shape[1])
    return coefficients[:, left] * coefficients[:, right]


def _ridge(x, y, relative_penalty):
    gram = x.T @ x
    gram.flat[::len(gram) + 1] += relative_penalty * len(x)
    return np.linalg.solve(gram, x.T @ y)


@dataclass(frozen=True)
class FlowROM:
    """POD coefficients predicted from operating parameters and decoded to flow states."""

    input_mean: np.ndarray
    input_scale: np.ndarray
    centers: np.ndarray
    bandwidth: float
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    map_weights: np.ndarray
    state_mean: np.ndarray
    basis: np.ndarray
    latent_scale: np.ndarray
    qoi_mean: np.ndarray
    qoi_scale: np.ndarray
    quadratic_mean: np.ndarray
    quadratic_weights: np.ndarray

    @property
    def rank(self):
        return len(self.basis)

    @property
    def nonlinear(self):
        return len(self.quadratic_weights) > 0

    def predict(self, x):
        array = np.asarray(x, dtype=np.float64)
        single = array.ndim == 1
        inputs = _matrix(array[None, :] if single else array, "Design inputs")
        if inputs.shape[1] != len(self.input_mean):
            raise ValueError("Design parameters differ from the fitted flow ROM")
        features = _parameter_features((inputs - self.input_mean) / self.input_scale, self.centers, self.bandwidth)
        encoded = ((features - self.feature_mean) / self.feature_scale) @ self.map_weights
        latent = encoded[:, :self.rank]
        states = self.state_mean + (latent * self.latent_scale) @ self.basis
        if self.nonlinear:
            quadratic = _quadratic_features(latent) - self.quadratic_mean
            states += quadratic @ self.quadratic_weights
        qoi = None
        if len(self.qoi_mean):
            qoi = self.qoi_mean + encoded[:, self.rank:] * self.qoi_scale
        if single:
            return states[0], None if qoi is None else qoi[0]
        return states, qoi

    def as_arrays(self):
        """Return plain arrays for a reproducible NumPy archive without pickle."""
        return {
            "schema": np.array(SCHEMA),
            "input_mean": self.input_mean,
            "input_scale": self.input_scale,
            "centers": self.centers,
            "bandwidth": np.array(self.bandwidth),
            "feature_mean": self.feature_mean,
            "feature_scale": self.feature_scale,
            "map_weights": self.map_weights,
            "state_mean": self.state_mean,
            "basis": self.basis,
            "latent_scale": self.latent_scale,
            "qoi_mean": self.qoi_mean,
            "qoi_scale": self.qoi_scale,
            "quadratic_mean": self.quadratic_mean,
            "quadratic_weights": self.quadratic_weights,
        }


def fit_rom(x, snapshots, qoi=None, *, rank=4, nonlinear=True):
    """Fit the predictor and decoder on supplied training cases only.

    snapshots are registered field vectors. Optional QoIs must be provided by
    the reference solves and are regressed independently of reconstructed states.
    """
    inputs = _matrix(x, "Design inputs")
    states = _matrix(snapshots, "Flow snapshots")
    labels = None if qoi is None else _matrix(qoi, "Measured quantities of interest")
    if (len(inputs) < 2 or len(inputs) != len(states)
            or (labels is not None and len(labels) != len(inputs))):
        raise ValueError("Fit requires at least two aligned design, snapshot and label rows")
    if type(rank) is not int or rank < 1:
        raise ValueError("POD rank must be a positive integer")

    input_mean = inputs.mean(axis=0)
    input_scale = _scale(inputs)
    normalized = (inputs - input_mean) / input_scale
    centers, bandwidth = _spread_centers(normalized)
    features = _parameter_features(normalized, centers, bandwidth)
    feature_mean = features.mean(axis=0)
    feature_scale = _scale(features)

    state_mean = states.mean(axis=0)
    centered = states - state_mean
    _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
    cutoff = np.finfo(float).eps * max(centered.shape) * singular[0]
    effective_rank = min(rank, len(inputs) - 1, int(np.count_nonzero(singular > cutoff)))
    basis = vectors[:effective_rank]
    projection = centered @ basis.T
    latent_scale = _scale(projection)
    encoded = projection / latent_scale
    measured = encoded
    qoi_mean = np.empty(0)
    qoi_scale = np.empty(0)
    if labels is not None:
        qoi_mean = labels.mean(axis=0)
        qoi_scale = _scale(labels)
        measured = np.column_stack((encoded, (labels - qoi_mean) / qoi_scale))
    map_weights = _ridge((features - feature_mean) / feature_scale, measured, relative_penalty=1e-4)

    quadratic_mean = np.empty(0)
    quadratic_weights = np.empty((0, states.shape[1]))
    if nonlinear and effective_rank:
        quadratic = _quadratic_features(encoded)
        quadratic_mean = quadratic.mean(axis=0)
        remaining_state = centered - projection @ basis
        quadratic_weights = _ridge(quadratic - quadratic_mean, remaining_state, relative_penalty=1e-3)

    return FlowROM(input_mean, input_scale, centers, bandwidth, feature_mean, feature_scale, map_weights,
                   state_mean, basis, latent_scale, qoi_mean, qoi_scale, quadratic_mean, quadratic_weights)
