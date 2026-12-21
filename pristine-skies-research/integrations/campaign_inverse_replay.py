"""Evaluate wing-planform inverse proposals on a pinned sizing archive."""

from collections import defaultdict
import csv
from dataclasses import dataclass
import json
import math
import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from ps.core import ROOT, digest, read, save


SOURCE = ROOT.parents[1] / "work/pavana_expansion_2026-12-01"
OUTPUT = ROOT / "artifacts/master_campaign/inverse_replay"
PINS = {
    "aerogen_pinned.csv": "82a0f18a55f1c20dc1b5edb5fbed017afda34700a3cd851bf45248bd9afabc37",
    "aerogen_training.json": "8de46d6a77bc70172a7dcc7ddadb78e2b75d74fb87d0e8fd16b46ad7d2313f7e",
    "aerogen_audit.jsonl": "4d1b72ee8872368db167c452773cf1afb609baf896ee49d1a6410938562976a2",
}
CONTEXT = ("passengers", "range_nmi", "cruise_mach", "cruise_altitude_m")
GEOMETRY = ("span_m", "area_m2", "sweep_deg", "taper")
BIN_WIDTHS = np.array((1, 400, .04, 2000))
TRAIN_NEIGHBORHOOD = np.array((24, 600, .055, 3000))
MAX_NEIGHBORS = 48
MIN_NEIGHBORS = 12
TARGET_QUANTILES = (.25, .5)
BUDGET = 6
MIN_BOARD_SIZE = 12
SEED = 541
RIDGE_ALPHA = 8.0
METHODS = ("random", "nearest_archive_inverse", "ridge_inverse")


@dataclass(frozen=True)
class Design:
    source_row: int
    context: tuple
    geometry: tuple


def screened_dataset():
    for name, expected in PINS.items():
        if digest(SOURCE / name) != expected:
            raise ValueError(f"Pinned AeroGen source changed: {name}")
    reference = read(SOURCE / "aerogen_training.json")
    partitions = {
        row_id: split for split, details in reference["partition"].items() for row_id in details["source_rows"]
    }
    with (SOURCE / "aerogen_audit.jsonl").open(encoding="utf-8") as stream:
        reviewed = [json.loads(line) for line in stream]
    retained = {row["source_row"]: row for row in reviewed if row["retained_for_replay"]}
    if set(retained) != set(partitions) or len(partitions) != reference["used_rows"]:
        raise ValueError("Archived screening and split membership disagree")

    splits = {name: [] for name in reference["partition"]}
    oracle = {name: {} for name in splits}
    with (SOURCE / "aerogen_pinned.csv").open(newline="", encoding="utf-8-sig") as stream:
        for source_row, record in enumerate(csv.DictReader(stream), 2):
            if source_row not in partitions:
                continue
            scope = partitions[source_row]
            check = retained[source_row]
            context = tuple(check[field] for field in CONTEXT)
            geometry = (check["wingspan_m"], check["wing_area_m2"], float(record["sweep (wing.sweep)"]),
                        float(record["taper (wing.taper)"]))
            cost = 1000 * check["reported_fuel_kg"] / (check["passengers"] * check["range_nmi"])
            if not all(math.isfinite(value) for value in (*context, *geometry, cost)) or cost <= 0:
                raise ValueError(f"Invalid numeric evidence at {source_row}")
            splits[scope].append(Design(source_row, context, geometry))
            oracle[scope][source_row] = cost
    for name, rows in splits.items():
        details = reference["partition"][name]
        if len(rows) != details["n"] or set(row.context[0] for row in rows) != set(details["passenger_counts"]):
            raise ValueError(f"AeroGen {name} assignment changed")
    return splits, oracle, reference


def input_matrix(context, target):
    return np.column_stack((context, np.log(target)))


class InverseModels:
    """Group-aware support check and a fixed rank-three linear inverse."""

    def __init__(self, designs, labels):
        self.context = np.array([row.context for row in designs])
        self.fuel = np.array([labels[row.source_row] for row in designs])
        self.row_ids = np.array([row.source_row for row in designs])
        geometry = np.array([row.geometry for row in designs])
        self.geometry_mean = geometry.mean(axis=0)
        self.geometry_scale = geometry.std(axis=0)
        self.geometry = (geometry - self.geometry_mean) / self.geometry_scale
        _, singular_values, vectors = np.linalg.svd(self.geometry, full_matrices=False)
        self.basis = vectors[:3]
        self.variance_explained = float(np.sum(singular_values[:3] ** 2) / np.sum(singular_values ** 2))
        inputs = input_matrix(self.context, self.fuel)
        self.input_mean, self.input_scale = inputs.mean(axis=0), inputs.std(axis=0)
        x = (inputs - self.input_mean) / self.input_scale
        y = self.geometry @ self.basis.T
        self.weights = np.linalg.solve(x.T @ x + RIDGE_ALPHA * np.eye(x.shape[1]), x.T @ y)

    def neighbors(self, context):
        differences = (self.context - context) / TRAIN_NEIGHBORHOOD
        possible = np.flatnonzero(np.all(np.abs(differences) <= 1, axis=1))
        squared = (differences[possible] ** 2).sum(axis=1)
        return possible[np.argsort(squared, kind="stable")[:MAX_NEIGHBORS]]

    def support_reason(self, neighbors, target):
        if not math.isfinite(target) or target <= 0:
            return "invalid_fuel_intensity_target"
        if len(neighbors) < MIN_NEIGHBORS:
            return "insufficient_matching_training_conditions"
        fuel = self.fuel[neighbors]
        if target < float(fuel.min()) or target > float(fuel.max()):
            return "target_outside_local_training_fuel_range"
        return None

    def propose(self, context, target, neighbors, pool, seed):
        reason = self.support_reason(neighbors, target)
        if reason:
            return {"rejected": reason}
        eligible = neighbors[self.fuel[neighbors] <= target]
        reduced = input_matrix(np.atleast_2d(context), [target])[0]
        center = ((reduced - self.input_mean) / self.input_scale) @ self.weights @ self.basis
        seen = np.array([row.source_row for row in pool])
        geometry = (np.array([row.geometry for row in pool]) - self.geometry_mean) / self.geometry_scale

        # Geometry is available, while fuel outcomes remain in the replay oracle.
        baseline_queries = []
        for prototype in eligible:
            distance = ((geometry - self.geometry[prototype]) ** 2).sum(axis=1)
            ranked = np.argsort(distance, kind="stable")
            baseline_queries.append(next(int(seen[i]) for i in ranked if int(seen[i]) not in baseline_queries))
            if len(baseline_queries) == BUDGET:
                break
        if len(baseline_queries) < BUDGET:
            nearest = int(eligible[0])
            distance = ((geometry - self.geometry[nearest]) ** 2).sum(axis=1)
            choices = (int(seen[i]) for i in np.argsort(distance, kind="stable"))
            baseline_queries.extend([row for row in choices if row not in baseline_queries][:BUDGET - len(baseline_queries)])

        model_distance = ((geometry - center) ** 2).sum(axis=1)
        return {
            "random": np.random.default_rng(seed).choice(seen, BUDGET, replace=False).tolist(),
            "nearest_archive_inverse": baseline_queries,
            "ridge_inverse": seen[np.argsort(model_distance, kind="stable")[:BUDGET]].tolist(),
            "reference_training_rows": self.row_ids[eligible[:BUDGET]].tolist(),
            "ridge_prototype": (center * self.geometry_scale + self.geometry_mean).tolist(),
        }


def boards(designs):
    groups = defaultdict(list)
    for row in designs:
        group = tuple(np.floor(np.array(row.context) / BIN_WIDTHS).astype(int).tolist())
        groups[group].append(row)
    return {group: rows for group, rows in sorted(groups.items()) if len(rows) >= MIN_BOARD_SIZE}


def score_pool(pool, oracle, proposals, target):
    pool_rows = {row.source_row for row in pool}
    # Read queried outcomes only after every method has frozen its query list.
    measured = {}
    for method in METHODS:
        queries = proposals[method]
        if len(queries) != BUDGET or len(set(queries)) != BUDGET or not set(queries) <= pool_rows:
            raise ValueError(f"Illegal {method} queries")
        measured[method] = [(index, oracle[index]) for index in queries]
    best_possible = min(oracle[row] for row in pool_rows)
    scores = {}
    for method, observations in measured.items():
        best = min(value for _, value in observations)
        scores[method] = {"observations": observations, "best": best, "attained": best <= target,
                          "regret_pct": 100 * (best / best_possible - 1)}
    return {"oracle_best": best_possible, "oracle_target_reachable": best_possible <= target, "methods": scores}


def replay(models, designs, oracle):
    groups = boards(designs)
    experiments, rejections = [], []
    for ordinal, (group, pool) in enumerate(groups.items()):
        context = (np.array(group) + (0, .5, .5, .5)) * BIN_WIDTHS
        neighbors = models.neighbors(context)
        if len(neighbors) < MIN_NEIGHBORS:
            rejections.append({"board": group, "training_neighbors": len(neighbors),
                               "reason": "insufficient_matching_training_conditions"})
            continue
        costs = models.fuel[neighbors]
        low_control = float(costs.min()) * .9
        rejection = models.propose(context, low_control, neighbors, pool, SEED)
        if rejection != {"rejected": "target_outside_local_training_fuel_range"}:
            raise ValueError("Out-of-range target unexpectedly received proposals")
        rejections.append({"board": group, "target": low_control, "reason": rejection["rejected"]})
        for position, quantile in enumerate(TARGET_QUANTILES):
            target = float(np.quantile(costs, quantile))
            job_seed = SEED + 2 * ordinal + position
            candidates = models.propose(context, target, neighbors, pool, job_seed)
            experiments.append({"board": group, "context": context.tolist(), "pool_size": len(pool),
                                "neighbor_count": len(neighbors), "target": target, "seed": job_seed,
                                "training_quantile": quantile, "proposals": candidates,
                                **score_pool(pool, oracle, candidates, target)})
    if not experiments:
        raise ValueError("No supported replay boards")
    reachable = [row for row in experiments if row["oracle_target_reachable"]]
    metrics = {}
    for method in METHODS:
        outcomes = [case["methods"][method] for case in experiments]
        metrics[method] = {"attained": sum(row["attained"] for row in outcomes),
                           "attainment_fraction": float(np.mean([row["attained"] for row in outcomes])),
                           "mean_regret_pct": float(np.mean([row["regret_pct"] for row in outcomes]))}
    return {
        "boards": len(groups), "attempted_targets": len(experiments), "oracle_reachable_targets": len(reachable),
        "rejections": rejections, "metrics": metrics, "experiments": experiments,
    }


def main():
    data, oracle, source = screened_dataset()
    models = InverseModels(data["train"], oracle["train"])
    # The same frozen settings are used on both holdouts. Validation is descriptive.
    evaluated = {name: replay(models, data[name], oracle[name]) for name in ("validation", "test")}
    report = {
        "scope": "Held-out external sizing archive inverse replay",
        "fuel_metric": "modeled grams per passenger-nautical-mile on AeroGen's own mission",
        "source": source["source_url"], "input_sha256": PINS,
        "code_sha256": digest(__file__), "partitions": {k: len(v) for k, v in data.items()},
        "partition_passenger_counts": {k: v["passenger_counts"] for k, v in source["partition"].items()},
        "context_fields": CONTEXT, "observable_geometry_fields": GEOMETRY,
        "board_bin_widths": BIN_WIDTHS.tolist(), "minimum_board_rows": MIN_BOARD_SIZE,
        "train_neighborhood_half_widths": TRAIN_NEIGHBORHOOD.tolist(), "training_neighbor_limits": [MIN_NEIGHBORS, MAX_NEIGHBORS],
        "target_training_quantiles": TARGET_QUANTILES, "query_budget_per_method_per_target": BUDGET,
        "ridge_alpha": RIDGE_ALPHA, "geometry_pca_rank": 3, "geometry_pca_training_variance": models.variance_explained,
        "pavana_reference_mission_gate": "Rejected because the archive protocol uses publisher-specific sizing missions and reserves",
        "native_solver_calls": 0, "whole_aircraft_feasibility": "unresolved",
        "limits": ["Observable archive geometries are used to map prototypes. No new aircraft is generated.",
                   "Published fuel and range are modeled sizing outcomes. The gate is empirical support, not engineering feasibility.",
                   "Original plausibility filters use source outcomes before splitting. Hidden fuel values are withheld from ranking within that screened pool.",
                   "Passenger counts are held out within one design generator. Repeated targets share boards and are not independent trials.",
                   "Range, Mach and altitude are comparable by coarse bins. Engine and other design variables can vary across the query pool."],
        **evaluated,
    }
    test = evaluated["test"]
    summary = {
        "scope": "Inverse wing-planform proposals on modeled AeroGen sizing archive. Candidate fuel is read only after query commitment.",
        "screened_source_rows": sum(len(rows) for rows in data.values()), "heldout_seats": source["partition"]["test"]["passenger_counts"],
        "heldout_boards": test["boards"], "heldout_targets": test["attempted_targets"], "oracle_reachable_targets": test["oracle_reachable_targets"],
        "queries_per_method_target": BUDGET, "methods": test["metrics"],
        "too_ambitious_targets_rejected": sum(r["reason"] == "target_outside_local_training_fuel_range" for r in test["rejections"]),
        "pavana_mission_eligible": False, "native_solver_calls": 0,
    }
    save(OUTPUT / "inverse_replay.json", report)
    save(OUTPUT / "campaign_summary.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
