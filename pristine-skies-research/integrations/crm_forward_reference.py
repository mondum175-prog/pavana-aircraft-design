"""Grouped forward-coefficient reference experiment on measured NASA CRM NTF197 data."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import io
import json
import math
import os
from pathlib import Path
import random
import sys
from tempfile import NamedTemporaryFile
import warnings

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parents[1]
DATA = WORKSPACE / "work" / "pavana_expansion_2026-12-01"
OUTPUT = PROJECT / "artifacts" / "master_campaign" / "forward_reference"
SOURCE = DATA / "nasa_crm_forces.jsonl"
AUDIT = DATA / "nasa_crm_validation.json"
SOURCE_SHA256 = "594bdf7f0816f2d0378a51d529b4205f5cdefb6859e509670293243663f00bab"
NASA_SOURCE = "https://commonresearchmodel.larc.nasa.gov/experimental-data/"
SEED = 197
CONDITION_FIELDS = (
    "alpha_flow_angularity_corrected_deg",
    "mach_freestream",
    "reynolds_chord_millions",
    "dynamic_pressure_freestream_psf",
)
TARGET_FIELDS = ("cl_twics", "cd_twics", "cm_twics")
MACH_SETTINGS = (.70, .75, .80, .83, .85, .86, .87, .88)
RE_SETTINGS = (5.0, 19.8, 30.0)
METHODS = ("polynomial_ridge", "small_mlp")

# Limit the local numerical libraries before they initialize in the dedicated CLI.
if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = "1"
sys.path[:0] = [str(PROJECT), str(DATA / "ml_dependencies")]

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits
from ps.core import digest, read, save


@dataclass(frozen=True)
class Point:
    record_id: str
    run: int
    configuration: tuple
    group: tuple
    conditions: tuple
    coefficients: tuple


def numbers(record, fields):
    values = tuple(record[field] for field in fields)
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise ValueError(f"Missing or non-finite value in {fields}")
    return values


def load_points():
    audit = read(AUDIT)
    if (audit["status"] != "PASS" or not audit["source_and_member_hashes_verified"]
            or audit["output_sha256"] != SOURCE_SHA256 or digest(SOURCE) != SOURCE_SHA256):
        raise ValueError("NASA archive must match the independently audited normalized data")
    sweeps = defaultdict(list)
    with SOURCE.open(encoding="utf-8") as rows:
        for line in rows:
            row = json.loads(line)
            sweeps[row["run"]].append(row)
    points = []
    for run, rows in sorted(sweeps.items()):
        # Assign every row in a run to one physical cell. Frequencies and
        # coefficient targets play no role in assigning the nominal conditions.
        configs = {
            (c["name"], c["tail_incidence_deg"], c["transition_strips_present"])
            for c in (row["configuration"] for row in rows)
        }
        if len(configs) != 1:
            raise ValueError(f"Configuration changed within NASA run {run}")
        config = configs.pop()
        mach, re = np.median([numbers(row["conditions"], CONDITION_FIELDS)[1:3] for row in rows], axis=0)
        nominal_mach = min(MACH_SETTINGS, key=lambda setting: abs(setting - mach))
        nominal_re = min(RE_SETTINGS, key=lambda setting: abs(setting - re))
        if abs(mach - nominal_mach) > .004 or abs(re - nominal_re) > .6:
            raise ValueError(f"NASA run {run} does not match a declared nominal test condition")
        logged_settings = {
            (row["run_log"]["nominal_mach"], row["run_log"]["reynolds_chord_millions"]) for row in rows
        }
        if logged_settings != {(nominal_mach, nominal_re)}:
            raise ValueError(f"NASA run {run} condition conflicts with the nominal run log")
        group = (*config, nominal_mach, nominal_re)
        for row in rows:
            conditions = numbers(row["conditions"], CONDITION_FIELDS)
            targets = numbers(row["coefficients"], TARGET_FIELDS)
            if conditions[2] <= 0 or conditions[3] <= 0 or targets[1] <= 0:
                raise ValueError(f"Invalid Reynolds number, dynamic pressure, or drag in run {run}")
            points.append(Point(row["record_id"], run, config, group, conditions, targets))
    if (len(points) != audit["normalized_rows"] or len(sweeps) != audit["source_runs"]
            or len({point.record_id for point in points}) != len(points)):
        raise ValueError("NASA point/run counts or identifiers failed consistency checks")
    return points


def split_points(points):
    """Hold out full condition cells within each observed configuration."""
    cells = defaultdict(set)
    for point in points:
        cells[point.configuration].add(point.group)
    rng = random.Random(SEED)
    assignment = {}
    for config in sorted(cells, key=repr):
        groups = sorted(cells[config], key=repr)
        if len(groups) < 3:
            raise ValueError(f"At least three groups are required to split {config}")
        rng.shuffle(groups)
        assignment[groups[0]] = "test"
        assignment[groups[1]] = "calibration"
        assignment.update(dict.fromkeys(groups[2:], "train"))
    # At least ten disjoint calibration cells obtain a finite 90% group-max
    # split-conformal rank. Leave a training cell in every configuration.
    for phase in ("calibration", "test"):
        target = max(10, math.ceil(.20 * len(assignment)))
        eligible = [key for key, value in assignment.items() if value == "train"]
        rng.shuffle(eligible)
        counts = Counter(key[:-2] for key in eligible)
        size = list(assignment.values()).count(phase)
        for group in eligible:
            if size >= target:
                break
            if counts[group[:-2]] > 1:
                counts[group[:-2]] -= 1
                assignment[group] = phase
                size += 1
        if size != target:
            raise ValueError(f"Insufficient condition groups to make the requested {phase} split")
    return {phase: [p for p in points if assignment[p.group] == phase]
            for phase in ("train", "calibration", "test")}


def base_features(points, categories):
    conditions = np.array([point.conditions for point in points], dtype=float)
    # Log Reynolds is a conventional smooth representation of a wide range.
    conditions[:, 2] = np.log(conditions[:, 2])
    indices = {tuple(config): index for index, config in enumerate(categories)}
    one_hot = np.eye(len(indices))[[indices[point.configuration] for point in points]]
    return conditions, one_hot


def polynomial(conditions, one_hot):
    alpha, mach, reynolds, pressure = conditions.T
    return np.column_stack((
        np.ones(len(conditions)), conditions, conditions**2,
        alpha**3, alpha * mach, alpha * reynolds, alpha * pressure, mach * reynolds,
        one_hot, alpha[:, None] * one_hot, alpha[:, None]**2 * one_hot, mach[:, None] * one_hot,
    ))


def fit(train):
    categories = sorted({point.configuration for point in train}, key=repr)
    conditions, one_hot = base_features(train, categories)
    y = np.array([point.coefficients for point in train])
    counts = Counter(point.group for point in train)
    sample_weights = np.array([1 / counts[point.group] for point in train])
    sample_weights /= sample_weights.mean()
    x_mean = np.average(conditions, axis=0, weights=sample_weights)
    y_mean = np.average(y, axis=0, weights=sample_weights)
    x_scale = np.sqrt(np.average((conditions - x_mean)**2, axis=0, weights=sample_weights))
    y_scale = np.sqrt(np.average((y - y_mean)**2, axis=0, weights=sample_weights))
    if min(x_scale) <= 0 or min(y_scale) <= 0:
        raise ValueError("A training input or objective was constant")
    normalized = (conditions - x_mean) / x_scale
    gy = (y - y_mean) / y_scale
    design = polynomial(normalized, one_hot)
    # Standardized inputs and multi-output targets share one predetermined penalty.
    ridge = .5 * np.eye(design.shape[1])
    ridge[0, 0] = 0
    root_weights = np.sqrt(sample_weights)[:, None]
    coefficients = np.linalg.lstsq(
        np.vstack((root_weights * design, ridge)),
        np.vstack((root_weights * gy, np.zeros((design.shape[1], y.shape[1])))),
        rcond=None,
    )[0]
    neural = MLPRegressor(
        hidden_layer_sizes=(24, 16), activation="tanh", solver="lbfgs",
        random_state=SEED, alpha=.001, max_iter=700, max_fun=900,
    )
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", ConvergenceWarning)
        neural.fit(np.column_stack((normalized, one_hot)), gy, sample_weight=sample_weights)
    support = []
    for category in categories:
        values = np.array([point.conditions for point in train if point.configuration == category])
        support.append(np.column_stack((values.min(axis=0), values.max(axis=0))).tolist())
    return {
        "scope": "NASA CRM NTF197 wind-tunnel coefficient reference only",
        "configurations": [list(config) for config in categories],
        "scalers": {"input_mean": x_mean.tolist(), "input_scale": x_scale.tolist(),
                    "output_mean": y_mean.tolist(), "output_scale": y_scale.tolist()},
        "per_configuration_training_input_ranges": support,
        "polynomial_ridge": {"weights": coefficients.tolist(), "ridge_penalty": .25},
        "small_mlp": {"weights": [layer.tolist() for layer in neural.coefs_],
                      "biases": [layer.tolist() for layer in neural.intercepts_],
                      "iterations": neural.n_iter_, "convergence_warning": any(
                          issubclass(w.category, ConvergenceWarning) for w in recorded)},
    }


def predict(model, points, method):
    x, categories = base_features(points, model["configurations"])
    scalers = model["scalers"]
    x = (x - scalers["input_mean"]) / scalers["input_scale"]
    if method == "polynomial_ridge":
        y = polynomial(x, categories) @ model[method]["weights"]
    elif method == "small_mlp":
        y = np.column_stack((x, categories))
        parameters = model[method]
        last = len(parameters["weights"]) - 1
        for i, (weights, biases) in enumerate(zip(parameters["weights"], parameters["biases"], strict=True)):
            y = y @ weights + biases
            if i < last:
                y = np.tanh(y)
    else:
        raise ValueError(f"Unknown method: {method}")
    return y * scalers["output_scale"] + scalers["output_mean"]


def support_screen(model, point):
    """Reject clearly out-of-range features before the public prediction API."""
    configs = [tuple(config) for config in model["configurations"]]
    if point.configuration not in configs:
        return False
    bounds = model["per_configuration_training_input_ranges"][configs.index(point.configuration)]
    return all(low <= value <= high for value, (low, high) in zip(point.conditions, bounds, strict=True))


def reference_query(output, request, method):
    base = {"classification": "CRM wind-tunnel surrogate prediction", "optimizer_eligible": False,
            "method": method, "measured": False, "status": "abstained"}
    if request.get("model") != "NASA Common Research Model" or request.get("test") != 197:
        return base | {"reason": "Only the declared NASA CRM NTF197 reference family is supported"}
    metadata = request["configuration"]
    transition = metadata["transition_strips_present"]
    tail = metadata["tail_incidence_deg"]
    if type(transition) is not bool or (tail is not None and type(tail) not in (float, int)):
        raise ValueError("Configuration must include a boolean strip state and numeric or null tail incidence")
    configuration = (metadata["name"], tail, transition)
    conditions = numbers(request["conditions"], CONDITION_FIELDS)
    point = Point("query", 0, configuration, (), conditions, ())
    model = read(output / "models.json")["studies"]["grouped_test"]
    if not support_screen(model, point):
        return base | {"reason": "Unseen configuration or outside its per-input training range"}
    with threadpool_limits(limits=1):
        estimates = predict(model, [point], method)[0]
    if not np.all(np.isfinite(estimates)) or estimates[1] <= 0:
        return base | {"reason": "Predicted values fail the finite positive-drag screen"}
    metrics_record = read(output / "metrics.json")
    empirical = metrics_record["metrics"]["grouped_test"][method]["empirical_residual_bands"]
    return base | {
        "status": "estimated_in_marginal_range",
        "coefficients": dict(zip(TARGET_FIELDS, estimates.tolist(), strict=True)),
        "empirical_residual_half_width": empirical["half_width"],
        "limitation": "Training range is a marginal screen. Errors are empirical and do not establish joint "
                      "coverage, complete aircraft aerodynamic validity, or an engineering confidence bound.",
    }


def group_indices(points):
    groups = defaultdict(list)
    for index, point in enumerate(points):
        groups[point.group].append(index)
    return dict(groups)


def metrics(points, prediction):
    measured = np.array([point.coefficients for point in points])
    error = prediction - measured
    groups = group_indices(points)
    return {
        "point_count": len(points),
        "group_count": len(groups),
        "negative_drag_predictions": int(np.sum(prediction[:, 1] < 0)),
        "targets": {
            target: {
                "mae": float(np.mean(abs(error[:, i]))),
                "group_equal_mae": float(np.mean([np.mean(abs(error[ix, i])) for ix in groups.values()])),
                "rmse": float(np.sqrt(np.mean(error[:, i] ** 2))),
                "p95_absolute": float(np.quantile(abs(error[:, i]), .95)),
                "max_absolute": float(np.max(abs(error[:, i]))),
                "bias": float(np.mean(error[:, i])),
            } for i, target in enumerate(TARGET_FIELDS)
        },
    }


def calibrated_uncertainty(model, calibration, test, method, test_prediction):
    calibration_y = np.array([point.coefficients for point in calibration])
    scale = np.array(model["scalers"]["output_scale"])
    abs_scaled = abs(predict(model, calibration, method) - calibration_y) / scale
    groups = group_indices(calibration)
    scores = np.sort([np.max(abs_scaled[indices]) for indices in groups.values()])
    rank = math.ceil(.90 * (len(scores) + 1))
    if rank > len(scores):
        raise ValueError("Too few groups for a finite 90% group-max calibration rank")
    interval = scale * scores[rank - 1]
    test_y = np.array([point.coefficients for point in test])
    covered = abs(test_y - test_prediction) <= interval
    test_groups = group_indices(test)
    group_hits = sum(bool(covered[indices].all()) for indices in test_groups.values())
    return {
        "method": "Simultaneous max residual per complete calibration condition group across three scaled targets",
        "nominal_level_if_exchangeable": .90,
        "calibration_group_count": len(scores),
        "rank_one_indexed": rank,
        "half_width": dict(zip(TARGET_FIELDS, interval.tolist(), strict=True)),
        "test_covered_groups": group_hits,
        "test_group_count": len(test_groups),
        "test_covered_points_all_targets_fraction": float(np.mean(covered.all(axis=1))),
        "limitation": "Empirical held-out residual bands. Limited groups, fixed condition selection, and experimental "
                      "dependence do not establish exchangeability or a calibrated engineering confidence bound.",
    }


def in_bounds_metrics(model, points, predictions):
    mask = np.array([support_screen(model, point) for point in points])
    supported = [point for point, ok in zip(points, mask, strict=True) if ok]
    return {"in_bounds_points": len(supported), "abstain_points": len(points) - len(supported),
            "supported_metrics": metrics(supported, predictions[mask]) if supported else None}, mask


def experiment(points):
    split = split_points(points)
    main = fit(split["train"])
    train_other_machs = [p for p in points if p.group[-2] != .85]
    stress_test = [p for p in points if p.group[-2] == .85]
    stress = fit(train_other_machs)
    cases = {"grouped_test": (main, split["test"]), "leave_nominal_mach_0_85_out": (stress, stress_test)}
    results, prediction_rows = {}, []
    for study, (model, test) in cases.items():
        results[study] = {}
        for method in METHODS:
            predictions = predict(model, test, method)
            support, mask = in_bounds_metrics(model, test, predictions)
            numbers = metrics(test, predictions) | {"training_input_box_screen": support}
            if study == "grouped_test":
                numbers["empirical_residual_bands"] = calibrated_uncertainty(
                    main, split["calibration"], test, method, predictions
                )
            results[study][method] = numbers
            for point, estimate, supported in zip(test, predictions, mask, strict=True):
                prediction_rows.append((study, method, point.record_id, point.run, *point.group,
                                        bool(supported), *point.conditions, *point.coefficients, *estimate))
    checkpoints = {"format": 1, "optimizer_eligible": False, "condition_fields": CONDITION_FIELDS,
                   "target_fields": TARGET_FIELDS, "studies": {name: model for name, (model, _) in cases.items()}}
    splits = {
        "group_fields": ["configuration", "tail_incidence_deg", "transition_strips", "nominal_mach",
                         "nominal_reynolds_millions"],
        "grouped_test": {part: summarize(rows) for part, rows in split.items()},
        "leave_nominal_mach_0_85_out": {"train": summarize(train_other_machs), "test": summarize(stress_test)},
    }
    return checkpoints, splits, results, prediction_rows


def summarize(points):
    grouped = group_indices(points)
    return {
        "point_count": len(points),
        "run_count": len({point.run for point in points}),
        "group_count": len(grouped),
        "groups": [{"key": group, "runs": sorted({points[i].run for i in grouped[group]}),
                    "point_count": len(grouped[group])} for group in sorted(grouped, key=repr)],
    }


def write_predictions(path, rows):
    stream = io.StringIO(newline="")
    output = csv.writer(stream, lineterminator="\n")
    output.writerow((
        "study", "method", "record_id", "run", "configuration", "tail_incidence_deg", "transition_strips",
        "nominal_mach", "nominal_reynolds_millions", "inside_training_input_box", *CONDITION_FIELDS,
        *("observed_" + field for field in TARGET_FIELDS), *("predicted_" + field for field in TARGET_FIELDS),
    ))
    output.writerows(rows)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8", newline="") as handle:
        handle.write(stream.getvalue())
    os.replace(handle.name, path)


def run(output):
    points = load_points()
    with threadpool_limits(limits=1):
        models, splits, metrics_by_study, predictions = experiment(points)
    save(output / "models.json", models)
    save(output / "splits.json", splits)
    save(output / "metrics.json", {
        "classification": "measured-reference regression study",
        "data_sha256": digest(SOURCE),
        "data_audit_sha256": digest(AUDIT),
        "script_sha256": digest(Path(__file__)),
        "source": NASA_SOURCE,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scikit_learn": sklearn_version,
        "scheduler_constraints": {"compute": "CPU only", "threads": 1, "solver_calls": 0},
        "seed": SEED,
        "metrics": metrics_by_study,
        "mlp_convergence": {study: {key: model["small_mlp"][key]
                                    for key in ("convergence_warning", "iterations")}
                            for study, model in models["studies"].items()},
        "optimizer_eligible": False,
        "limitations": [
            "One NASA CRM model family. No aircraft-family, free-form geometry, or A71 generalization tested.",
            "The grouped split protects repeated exact nominal condition cells and entire sweeps. Neighboring "
            "conditions and the same configuration remain correlated. The Mach holdout is a separate stress study "
            "within this same archive and configuration family.",
            "Inputs use freestream/pre-TWICS conditions. Targets are measured TWICS corrected coefficients.",
            "The training-input box is a marginal range check. It cannot establish joint support, fidelity, or acceptance.",
            "Global CL/CD/CM only. No pressure, flow, loads, structural mass, operational margin, or mission fuel prediction.",
        ],
    })
    write_predictions(output / "predictions.csv", predictions)
    manifest = {name: digest(output / name) for name in ("metrics.json", "models.json", "splits.json", "predictions.csv")}
    save(output / "artifact_sha256.json", manifest)


def check(output):
    manifest = read(output / "artifact_sha256.json")
    expected = {"metrics.json", "models.json", "splits.json", "predictions.csv"}
    if set(manifest) != expected or any(digest(output / name) != checksum for name, checksum in manifest.items()):
        raise ValueError("Reference artifact checksum discrepancy")
    points = load_points()
    split = read(output / "splits.json")
    data = read(output / "metrics.json")
    if (data["data_sha256"] != digest(SOURCE) or data["data_audit_sha256"] != digest(AUDIT)
            or data["script_sha256"] != digest(Path(__file__))):
        raise ValueError("Reference artifact lineage differs from the current data or code")
    expected_splits = split_points(points)
    for phase, records in expected_splits.items():
        if read_compatible(summarize(records)) != split["grouped_test"][phase]:
            raise ValueError(f"Persisted {phase} split no longer matches its frozen recipe")
    models = read(output / "models.json")
    cases = {"grouped_test": expected_splits["test"],
             "leave_nominal_mach_0_85_out": [point for point in points if point.group[-2] == .85]}
    stress_record = split["leave_nominal_mach_0_85_out"]
    if (stress_record["test"] != read_compatible(summarize(cases["leave_nominal_mach_0_85_out"]))
            or stress_record["train"] != read_compatible(summarize([p for p in points if p.group[-2] != .85]))):
        raise ValueError("Persisted Mach holdout split no longer matches its frozen recipe")
    restored = {}
    with threadpool_limits(limits=1):
        for study, records in cases.items():
            for method in METHODS:
                estimates = predict(models["studies"][study], records, method)
                restored.update({(study, method, point.record_id): tuple(estimate)
                                 for point, estimate in zip(records, estimates, strict=True)})
    with (output / "predictions.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["study"], row["method"], row["record_id"])
            expected_prediction = restored.pop(key)
            recorded = [float(row["predicted_" + name]) for name in TARGET_FIELDS]
            if not np.allclose(expected_prediction, recorded, rtol=0, atol=1e-12):
                raise ValueError(f"Restored prediction differs for {key}")
    if restored:
        raise ValueError("Missing predictions in committed CSV")


def read_compatible(value):
    """Convert tuple-valued internal keys to their saved JSON representation."""
    return json.loads(json.dumps(value))


def write_campaign_summary(output):
    source = read(output / "metrics.json")
    splits = read(output / "splits.json")["grouped_test"]
    grouped = source["metrics"]["grouped_test"]
    stress = source["metrics"]["leave_nominal_mach_0_85_out"]
    save(output / "campaign_summary.json", {
        "evidence": "NASA CRM NTF197 measured wind-tunnel forward coefficient reference",
        "archive_points": sum(part["point_count"] for part in splits.values()),
        "archive_runs": sum(part["run_count"] for part in splits.values()),
        "condition_cells": sum(part["group_count"] for part in splits.values()),
        "grouped_split_points": {phase: part["point_count"] for phase, part in splits.items()},
        "grouped_test_group_equal_mae": {
            method: {target: round(grouped[method]["targets"][target]["group_equal_mae"], 6)
                     for target in TARGET_FIELDS} for method in METHODS
        },
        "mach_0_85_holdout_points": stress[METHODS[0]]["point_count"],
        "mach_0_85_holdout_group_equal_cd_mae": {
            method: round(stress[method]["targets"]["cd_twics"]["group_equal_mae"], 6) for method in METHODS
        },
        "grouped_test_points_in_marginal_training_range": grouped[METHODS[0]]["training_input_box_screen"]["in_bounds_points"],
        "optimizer_eligible": False,
        "solver_calls": 0,
        "limits": [
            "One model family. No A-71 geometry, pressure/flow fields, installed propulsion or mission fuel prediction.",
            "Ridge has lower held-cell drag error, while the MLP has lower Mach-holdout drag error.",
            "The MLP reached its iteration cap. Residual intervals are broad and are not engineering bounds.",
        ],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify and reproduce predictions using saved weights")
    mode.add_argument("--query", type=Path, help="Predict one declared NTF197 point from a request JSON")
    parser.add_argument("--method", choices=METHODS, default=METHODS[0], help="Response function used with --query")
    args = parser.parse_args()
    if not args.check and args.query is None:
        run(args.output)
    check(args.output)
    if args.query:
        print(json.dumps(reference_query(args.output, read(args.query), args.method), indent=2, allow_nan=False))
    else:
        if not args.check:
            write_campaign_summary(args.output)
        print(args.output / "metrics.json")


if __name__ == "__main__":
    main()
