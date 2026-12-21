"""Search pieces shared by the runners: quadratic surrogate, batch proposals and plateau detection."""
import numpy as np


def quadratic_features(x):
    x = np.atleast_2d(np.asarray(x, dtype=float))
    cross = [x[:, i] * x[:, j] for i in range(x.shape[1]) for j in range(i, x.shape[1])]
    return np.column_stack([np.ones(len(x)), x, *cross])


class Quadratic:
    """Ridge-regularised full quadratic. Induced drag at matched lift is close to quadratic in twist."""

    def __init__(self, ridge=1e-8):
        self.ridge = ridge
        self.weights = None

    def fit(self, x, y):
        a = quadratic_features(x)
        self.mean = float(np.mean(y))
        gram = a.T @ a + self.ridge * np.eye(a.shape[1])
        self.weights = np.linalg.solve(gram, a.T @ (np.asarray(y, dtype=float) - self.mean))
        return self

    def predict(self, x):
        return quadratic_features(x) @ self.weights + self.mean


def latin_hypercube(count, dims, rng):
    cells = (np.arange(count)[:, None] + rng.random((count, dims))) / count
    for d in range(dims):
        rng.shuffle(cells[:, d])
    return 2 * cells - 1


def surrogate_picks(x, y, count, rng, *, seen, quantum, repair, separation=0.02):
    """Lowest-predicted unseen points from a global pool plus a local pool around the measured best."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    dims = x.shape[1]
    if len(x) < (dims + 1) * (dims + 2) // 2 + 2 or count < 1:
        return []
    model = Quadratic().fit(x, y)
    best = x[int(np.argmin(y))]
    pools = [rng.uniform(-1, 1, (8000, dims))]
    for radius in (0.01, 0.03, 0.1, 0.3):
        pools.append(best + rng.normal(0, radius, (3000, dims)))
    pool = np.array([repair(p) for p in np.clip(np.vstack(pools), -1, 1)])
    order = np.argsort(model.predict(pool), kind="stable")
    chosen, keys = [], set(seen)
    for index in order:
        point = pool[index]
        key = tuple(int(v) for v in np.rint(point / quantum))
        if key in keys or any(np.linalg.norm(point - other) < separation for other in chosen):
            continue
        keys.add(key)
        chosen.append(point)
        if len(chosen) == count:
            break
    return chosen


class Plateau:
    """Declare a plateau when the best measured score stops improving by more than ``tolerance``."""

    def __init__(self, patience=6, tolerance=1e-5, minimum_generations=5):
        self.patience, self.tolerance, self.minimum = patience, tolerance, minimum_generations
        self.history = []

    def update(self, best):
        self.history.append(float(best))
        return self.reached

    @property
    def reached(self):
        h = self.history
        if len(h) < max(self.minimum, self.patience + 1):
            return False
        return h[-self.patience - 1] - h[-1] < self.tolerance
