"""Replay one coupled forward/inverse acquisition step within the AeroGen archive."""

from . import campaign_inverse_replay as inverse

import math

import numpy as np

from ps.core import ROOT, digest, save


OUTPUT = ROOT / "artifacts/master_campaign/forward_inverse_replay"
BUDGET = inverse.BUDGET
SHORTLIST = 2 * BUDGET
ALPHA = 16.0
METHODS = ("inverse_only", "forward_only", "forward_ranked_inverse")


def quadratic(features):
    left, right = np.triu_indices(features.shape[1])
    return np.column_stack((features, features[:, left] * features[:, right]))


class ForwardScorer:
    """Fixed quadratic ridge fit of log fuel intensity on training rows only."""

    def __init__(self, designs, oracle):
        data = np.array([(*row.context, *row.geometry) for row in designs])
        fuel = np.log([oracle[row.source_row] for row in designs])
        self.mean = data.mean(axis=0)
        self.scale = data.std(axis=0)
        x = quadratic((data - self.mean) / self.scale)
        self.feature_mean = x.mean(axis=0)
        self.log_fuel_mean = float(fuel.mean())
        centered = x - self.feature_mean
        self.coefficients = np.linalg.solve(centered.T @ centered + ALPHA * np.eye(centered.shape[1]),
                                           centered.T @ (fuel - self.log_fuel_mean))

    def predict_log_intensity(self, designs):
        x = np.array([(*row.context, *row.geometry) for row in designs])
        features = quadratic((x - self.mean) / self.scale) - self.feature_mean
        return features @ self.coefficients + self.log_fuel_mean


def expand_shortlist(models, pool, seed_ids):
    """Retain inverse selections and add their six nearest unused neighbors."""
    geometry = np.array([row.geometry for row in pool]) / models.geometry_scale
    indices = {row.source_row: index for index, row in enumerate(pool)}
    base = geometry[[indices[row_id] for row_id in seed_ids]]
    nearest = np.sum((geometry[:, None, :] - base[None, :, :]) ** 2, axis=2).min(axis=1)
    excluded = set(seed_ids)
    candidates = [pool[index].source_row for index in np.argsort(nearest, kind="stable")
                  if pool[index].source_row not in excluded]
    return [*seed_ids, *candidates[:SHORTLIST - len(seed_ids)]]


def plan(models, forward, designs):
    """Form every query list without accepting a held-out label container."""
    planned = []
    rejected = []
    for ordinal, (board, pool) in enumerate(inverse.boards(designs).items()):
        context = (np.array(board) + (0, .5, .5, .5)) * inverse.BIN_WIDTHS
        neighbors = models.neighbors(context)
        if len(neighbors) < inverse.MIN_NEIGHBORS:
            rejected.append(board)
            continue
        predictions = forward.predict_log_intensity(pool)
        if not np.all(np.isfinite(predictions)):
            raise ValueError("Nonfinite forward score")
        log_scores = {row.source_row: float(score) for row, score in zip(pool, predictions)}
        forward_queries = sorted(log_scores, key=log_scores.__getitem__)[:BUDGET]
        pool_ids = [row.source_row for row in pool]
        for position, quantile in enumerate(inverse.TARGET_QUANTILES):
            target = float(np.quantile(models.fuel[neighbors], quantile))
            proposed = models.propose(context, target, neighbors, pool, inverse.SEED + 2 * ordinal + position)
            inverse_queries = proposed["nearest_archive_inverse"]
            shortlist = expand_shortlist(models, pool, inverse_queries)
            coupled_queries = sorted(shortlist, key=log_scores.__getitem__)[:BUDGET]
            planned.append({
                "board": board, "target": target, "training_quantile": quantile, "pool_rows": pool_ids,
                "inverse_shortlist": shortlist, "all_forward_log_scores": log_scores,
                "queries": {"inverse_only": inverse_queries, "forward_only": forward_queries,
                            "forward_ranked_inverse": coupled_queries},
            })
    if not planned:
        raise ValueError("No eligible archived candidates")
    return planned, rejected


def measure(planned, oracle):
    outcomes = []
    for study in planned:
        measured = {}
        pool = set(study["pool_rows"])
        for method, queries in study["queries"].items():
            if len(queries) != BUDGET or len(set(queries)) != BUDGET or not set(queries) <= pool:
                raise ValueError(f"Incorrect evaluation budget or scope for {method}")
            measured[method] = [oracle[index] for index in queries]
        board_best = min(oracle[index] for index in pool)
        metric = {}
        for method, queried in measured.items():
            best = min(queried)
            metric[method] = {"observed_fuel_intensities": queried, "best": best, "meets_target": best <= study["target"],
                              "regret_pct": 100 * (best / board_best - 1)}
        outcomes.append({"plan": study, "oracle_best": board_best, "methods": metric})
    return outcomes


def aggregate(outcomes):
    summary = {}
    for method in METHODS:
        rows = [experiment["methods"][method] for experiment in outcomes]
        summary[method] = {"attained": sum(score["meets_target"] for score in rows),
                           "mean_regret_pct": float(np.mean([score["regret_pct"] for score in rows]))}
    return summary


def compare_pairs(outcomes):
    values = {}
    for reference in ("inverse_only", "forward_only"):
        counts = {"lower_regret": 0, "equal_regret": 0, "higher_regret": 0}
        for row in outcomes:
            candidate = row["methods"]["forward_ranked_inverse"]["best"]
            baseline = row["methods"][reference]["best"]
            verdict = "equal_regret" if math.isclose(candidate, baseline, rel_tol=1e-10) else (
                "lower_regret" if candidate < baseline else "higher_regret")
            counts[verdict] += 1
        values[reference] = counts
    return values


def main():
    designs, labels, receipt = inverse.screened_dataset()
    forward = ForwardScorer(designs["train"], labels["train"])
    models = inverse.InverseModels(designs["train"], labels["train"])
    results = {}
    for split in ("validation", "test"):
        planned, rejected = plan(models, forward, designs[split])
        observed = measure(planned, labels[split])
        results[split] = {"metrics": aggregate(observed), "pairwise_vs_forward_ranked_inverse": compare_pairs(observed),
                          "rejected_boards": rejected, "experiments": observed}
    summary = {
        "scope": "Exploratory same-board archive replay. Held-out outcomes were already exposed in inverse study. No independent release claim.",
        "heldout_targets": len(results["test"]["experiments"]), "queries_per_method_target": BUDGET,
        "inverse_shortlist_rows": SHORTLIST, "methods": results["test"]["metrics"],
        "coupled_pairwise": results["test"]["pairwise_vs_forward_ranked_inverse"], "native_solver_calls": 0,
        "pavana_mission_eligible": False,
    }
    save(OUTPUT / "campaign_summary.json", summary)
    save(OUTPUT / "forward_inverse_replay.json", {
        **summary, "source_url": receipt["source_url"], "archive_pins": inverse.PINS, "script_sha256": digest(__file__),
        "inverse_module_sha256": digest(inverse.__file__), "ridge_alpha": ALPHA,
        "target_units": "modeled grams per passenger-nautical-mile on the archive sizing mission",
        "fit_groups": receipt["partition"]["train"]["passenger_counts"], "results": results,
        "coupled_method": "Keep six inverse queries and add their six nearest observable neighbors; select six by the train-only forward score.",
        "limits": ["All methods consume six recorded fuel labels per target. Forward-only scores the full board cheaply.",
                   "Earlier inverse-test reports exposed these boards. Results are exploratory and require a new held-out set for confirmation.",
                   "Archived neighbors represent other existing configurations and missions. No new aircraft is generated."],
    })
    print(summary)


if __name__ == "__main__":
    main()
