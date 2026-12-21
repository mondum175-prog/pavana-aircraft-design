"""Train the airfoil drag surrogates on the measured trials and test whether the search has plateaued.

Two models per cohort: the quadratic ridge baseline and a GPU deep ensemble whose member
spread is the uncertainty. Scored on a random hold-out and on a frontier hold-out (the
lowest-drag 5% never seen in training), which is the case that matters for optimisation.
"""
import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import torch

from . import trials
from .safeio import save_json
from .search import Quadratic


class Ensemble:
    def __init__(self, dims, members=8, width=256, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.nets = [torch.nn.Sequential(
            torch.nn.Linear(dims, width), torch.nn.SiLU(), torch.nn.Linear(width, width), torch.nn.SiLU(),
            torch.nn.Linear(width, width), torch.nn.SiLU(), torch.nn.Linear(width, 1)).to(self.device)
            for _ in range(members)]

    def fit(self, x, y, epochs=3000, seed=0):
        x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        self.mean, self.scale = float(np.mean(y)), float(np.std(y))
        target = torch.as_tensor((y - self.mean) / self.scale, dtype=torch.float32, device=self.device)[:, None]
        for i, net in enumerate(self.nets):
            generator = torch.Generator(device=self.device).manual_seed(seed + i)
            # Bootstrap weights give each member a different view of the data.
            weights = torch.poisson(torch.ones(len(x), 1, device=self.device), generator=generator)
            optimiser = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-6)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs)
            for _ in range(epochs):
                optimiser.zero_grad(set_to_none=True)
                loss = (weights * (net(x) - target) ** 2).mean()
                loss.backward()
                optimiser.step()
                schedule.step()
        return self

    @torch.no_grad()
    def predict(self, x):
        x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        outputs = torch.stack([net(x)[:, 0] for net in self.nets]) * self.scale + self.mean
        return outputs.mean(0).cpu().numpy().astype(float), outputs.std(0).cpu().numpy().astype(float)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def study(cohort, x, y, epochs):
    rng = np.random.default_rng(0)
    report = {"cohort": cohort, "trials": int(len(x)), "controls": int(x.shape[1]),
              "measured_min_mean_cdiw": float(y.min()), "measured_best_controls_normalised": x[int(y.argmin())].tolist()}
    order = rng.permutation(len(x))
    cut = len(x) // 10
    frontier = np.argsort(y)[: len(x) // 20]
    splits = {"random_holdout": (order[cut:], order[:cut]),
              "frontier_holdout": (np.setdiff1d(np.arange(len(x)), frontier), frontier)}
    spread = float(y.max() - y.min())
    for name, (train, test) in splits.items():
        quadratic = Quadratic(1e-9).fit(x[train], y[train])
        ensemble = Ensemble(x.shape[1]).fit(x[train], y[train], epochs=epochs)
        mean, std = ensemble.predict(x[test])
        report[name] = {
            "test_points": int(len(test)),
            "quadratic_rmse_drag_counts": 1e4 * rmse(quadratic.predict(x[test]), y[test]),
            "ensemble_rmse_drag_counts": 1e4 * rmse(mean, y[test]),
            "ensemble_mean_predicted_sigma_drag_counts": 1e4 * float(std.mean()),
            "rmse_as_percent_of_measured_range": {"quadratic": 100 * rmse(quadratic.predict(x[test]), y[test]) / spread,
                                                  "ensemble": 100 * rmse(mean, y[test]) / spread}}
    # Plateau test on the full data: where does each model put its optimum inside the declared box?
    quadratic = Quadratic(1e-9).fit(x, y)
    ensemble = Ensemble(x.shape[1]).fit(x, y, epochs=epochs)
    corners = np.array(list(itertools.product((-1.0, 1.0), repeat=x.shape[1])))
    pool = np.vstack([rng.uniform(-1, 1, (400_000, x.shape[1])), corners])
    q = quadratic.predict(pool)
    e, s = ensemble.predict(pool)
    best = x[int(y.argmin())]
    step = 1e-2
    slopes = []
    for d in range(x.shape[1]):
        inside = best.copy()
        inside[d] -= np.sign(best[d] or 1.0) * step
        value, _ = ensemble.predict(np.stack([best, inside]))
        slopes.append(float((value[1] - value[0]) / step))
    report["plateau"] = {
        "quadratic_optimum_controls": pool[int(q.argmin())].tolist(), "quadratic_optimum_cdiw": float(q.min()),
        "ensemble_optimum_controls": pool[int(e.argmin())].tolist(), "ensemble_optimum_cdiw": float(e.min()),
        "ensemble_sigma_at_optimum": float(s[int(e.argmin())]),
        "measured_best_on_box_boundary": bool(np.all(np.abs(best[np.abs(best) > 0.5]) > 0.97)),
        "controls_at_limit": [bool(abs(v) > 0.97) for v in best],
        "drag_increase_per_unit_step_back_inside": slopes,
        "predicted_gain_left_inside_box_percent": 100 * float(max(0.0, y.min() - e.min()) / y.min())}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--cohorts", nargs="+", default=["four_control", "six_control", "two_control"])
    args = parser.parse_args(argv)
    data = trials.load(args.out)
    reports = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "target": "mean induced drag over CL 0.30, 0.35, 0.40 (measured VSPAERO, matched lift)"}
    for cohort in args.cohorts:
        x, y3, _ = data[cohort]
        start = time.monotonic()
        reports[cohort] = study(cohort, x, y3.mean(axis=1), args.epochs)
        reports[cohort]["train_seconds"] = time.monotonic() - start
        print(cohort, reports[cohort], flush=True)
        save_json(args.out / "airfoil_surrogate_report.json", reports)


if __name__ == "__main__":
    raise SystemExit(main())
