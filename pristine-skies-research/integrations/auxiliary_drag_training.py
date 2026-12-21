"""Fit drag-only PAVANA auxiliary models from the live, matched native archives.

The source databases are opened read-only. Each geometry family keeps its
current drag objective and normalization. Blocked validation withholds whole
regions in control space before the deployment models are refit.
"""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

from ps.core import ROOT, digest, read, save, utc
from .auxiliary_drag import DragModel, fit_drag


WORK = ROOT.parents[1] / "work" / "airfoil_tandem"
DEFAULT_OUTPUT = WORK / "auxiliary_drag_training"
BENCHMARK = ROOT.parent / "Pristine_Skies_Benchmark" / "benchmark.v1.json"
BENCHMARK_SHA256 = "7a289e2a62f1f328b9ddbaaabe91e27f00d5b6a9335149cf78842f0ecf4504ae"
MODEL_SCHEMA = "pavana-auxiliary-drag-model-v1"
TARGETS = (.30, .35, .40)
LIFT_TOLERANCE = 2e-5
CONTROL_RESOLUTION = 1_000_000
SPLIT_SEED = 7109
NOMINATION_BUDGET = 32


def target_drag(points):
    """Validate the signed lift targets and retrieve their induced drag coefficients."""
    if [point["target_cl"] for point in points] != list(TARGETS):
        raise ValueError("Expected the three pinned matched-lift targets")
    coefficients = []
    for point in points:
        actual, cd = point["actual_cl"], point["cdiw"]
        if (type(actual) not in (int, float) or type(cd) not in (int, float)
                or not math.isfinite(actual) or not math.isfinite(cd)
                or cd <= 0 or abs(actual - point["target_cl"]) > LIFT_TOLERANCE):
            raise ValueError("A reference point lacks positive drag at matched lift")
        coefficients.append(cd)
    return tuple(coefficients)


def cohorts():
    legacy = WORK / "continuous"
    expanded = WORK / "shape_search"
    wing = WORK / "wing_3d" / "continuous"
    old_pin = legacy / "contract.json"
    shape_pin = expanded / "contract.json"
    wing_pin = wing / "reference.json"
    stock_pin = WORK / "vspaero_optimum" / "native" / "summary.json"
    old, shape, spanwise, stock = (read(path) for path in (old_pin, shape_pin, wing_pin, stock_pin))
    native = spanwise["native_contract"]
    lineage = old["lineage"]
    if (old["lift_targets"] != list(TARGETS) or old["lift_tolerance"] != LIFT_TOLERANCE
            or old["mesh"] != native["mesh"] or stock["lineage"] != lineage
            or native["target_cl"] != list(TARGETS) or native["lift_tolerance"] != LIFT_TOLERANCE
            or native["benchmark_sha256"] != BENCHMARK_SHA256 or shape["legacy_contract"] != old
            or not spanwise["runtime_contract_id"]
            or any(native[name] != lineage[name] for name in ("model_sha256", "vspscript_sha256", "vspaero_sha256"))
            or native["reference_deck_sha256"] != lineage["ref_sha256"]
            or native["reference"] != shape["flight_conditions"] or native["reference"] != stock["reference"]
            or native["wake"] != {"nodes": old["wake_nodes"], "iterations": old["wake_iterations"],
                                  "relaxation": old["wake_relaxation"]}):
        raise ValueError("The training archives do not share the registered solver and flight condition")
    if [point["target_cl"] for point in spanwise["envelope"]] != list(TARGETS):
        raise ValueError("Wing reference envelope has unexpected lift points")
    wing_envelope = tuple(point["cdiw"] for point in spanwise["envelope"])
    if any(type(cd) not in (int, float) or not math.isfinite(cd) or cd <= 0 for cd in wing_envelope):
        raise ValueError("Wing reference envelope has invalid drag")
    return {
        "legacy": {
            "path": legacy / "search.sqlite3",
            "pins": [old_pin, stock_pin],
            "bounds": old["offset_limits"],
            "controls": ("fore", "aft"),
            "reference_drag": target_drag(stock["baseline"]["matched_points"]),
            "reference_ids": [stock["baseline"]["id"]] * 3,
            "objective": "mean_per_point_cdiw_ratio",
            "bins_per_control": 8,
        },
        "expanded": {
            "path": expanded / "search.sqlite3",
            "pins": [shape_pin],
            "bounds": shape["bounds"],
            "controls": ("fore", "aft", "mid", "reflex"),
            "reference_drag": target_drag(shape["baseline_points"]),
            "reference_ids": [shape["baseline_id"]] * 3,
            "objective": "mean_per_point_cdiw_ratio",
            "bins_per_control": 4,
        },
        "wing": {
            "path": wing / "search.sqlite3",
            "pins": [wing_pin],
            "bounds": [.0015, .0015, .0075, .01125, .0015, .0015],
            "controls": tuple(spanwise["offset_names"]),
            "reference_drag": wing_envelope,
            "reference_ids": [point["candidate_id"] for point in spanwise["envelope"]],
            "objective": "maximum_per_point_cdiw_ratio",
            "contract_id": spanwise["runtime_contract_id"],
            "bins_per_control": 3,
        },
    }


def sqlite_rows(spec):
    """Read small projections of the live native rows in one SQLite snapshot."""
    wing = "contract_id" in spec
    table = "queue" if wing else "trials"
    points = "matched_points" if wing else "points"
    fields = ["$.status", "$.offsets"]
    fields += [f"$.{points}[{i}].{field}" for i in range(3)
               for field in ("status", "target_cl", "actual_cl", "cdiw")]
    if wing:
        fields += ["$.native_contract.id", *(f"$.{points}[{i}].numerical_pass" for i in range(3))]
    field_sql = ", ".join("'" + field + "'" for field in fields)
    coordinates = "offsets" if wing else ", ".join(spec["controls"])
    target = "max_ratio" if wing else "score"
    source = spec["path"].resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(source, uri=True, timeout=15)) as db:
        db.execute("BEGIN")
        if wing:
            stamp, = db.execute("SELECT value FROM settings WHERE key='reference_sha256'").fetchone()
            if stamp != digest(spec["pins"][0]):
                raise ValueError("Wing database reference differs from the pinned envelope")
        query = (f"SELECT {coordinates}, {target}, "
                 f"CASE WHEN json_valid(result) AND json_array_length(result,'$.{points}')=3 "
                 f"THEN json_extract(result, {field_sql}) END "
                 f"FROM {table} WHERE state='matched' ORDER BY rowid")
        yield from db.execute(query)


def load_observations(spec):
    """Accept one finite native drag target per distinct geometry."""
    wing = "contract_id" in spec
    bounds = np.asarray(spec["bounds"], dtype=np.float64)
    if bounds.shape != (len(spec["controls"]),) or not np.isfinite(bounds).all() or np.any(bounds <= 0):
        raise ValueError("Invalid camber-control bounds")
    selected = {}
    rejected = scanned = 0
    for row in sqlite_rows(spec):
        scanned += 1
        *coords, score, payload = row
        try:
            if not payload or type(score) not in (float, int) or not math.isfinite(score) or score <= 0:
                raise ValueError
            status, offsets, *fields = json.loads(payload)
            if wing:
                raw_coords = json.loads(coords[0])
                if fields[12] != spec["contract_id"] or not all(value == 1 for value in fields[13:16]):
                    raise ValueError
            else:
                if not all(type(value) is int for value in coords):
                    raise ValueError
                raw_coords = tuple(value / CONTROL_RESOLUTION for value in coords)
            if (status != "matched" or len(raw_coords) != len(bounds) or not isinstance(offsets, list)
                    or len(offsets) != len(bounds)
                    or any(type(a) not in (int, float) or not math.isfinite(a) or abs(a) > b + 1e-12
                           or type(c) not in (int, float) or not math.isclose(a, c, rel_tol=0, abs_tol=1e-10)
                           for a, b, c in zip(raw_coords, bounds, offsets, strict=True))):
                raise ValueError
            ratios = []
            for i, lift in enumerate(TARGETS):
                point_status, target, actual, cd = fields[4 * i:4 * i + 4]
                if (point_status != "matched" or target != lift or type(actual) not in (int, float)
                        or type(cd) not in (int, float) or not math.isfinite(actual)
                        or not math.isfinite(cd) or abs(actual - lift) > LIFT_TOLERANCE or cd <= 0):
                    raise ValueError
                ratios.append(cd / spec["reference_drag"][i])
            expected = max(ratios) if wing else math.fsum(ratios) / 3
            if not math.isclose(score, expected, rel_tol=1e-9, abs_tol=1e-10):
                raise ValueError
        except (ValueError, TypeError, IndexError):
            rejected += 1
            continue
        geometry = tuple(raw_coords)
        prior = selected.setdefault(geometry, float(score))
        if not math.isclose(prior, score, rel_tol=1e-9, abs_tol=1e-10):
            raise ValueError("A matched geometry has conflicting archived drag objectives")
    if len(selected) < 35:
        raise ValueError(f"Only {len(selected)} distinct matching designs were available for training")
    x = np.asarray(list(selected), dtype=np.float64) / bounds
    y = np.asarray(list(selected.values()), dtype=np.float64)
    fingerprint = sha256(x.astype("<f8").tobytes())
    fingerprint.update(y.astype("<f8").tobytes())
    return x, y, {"matched_rows_scanned": scanned, "rejected_rows": rejected,
                  "duplicate_rows": scanned - rejected - len(y), "distinct_designs": len(y),
                  "design_response_sha256": fingerprint.hexdigest()}


def blocked_split(x, bins):
    # Bin close designs together before assigning entire cells to the holdout.
    cells = np.clip(np.floor((x + 1) * bins / 2).astype(np.int64), 0, bins - 1)
    _, groups = np.unique(cells, axis=0, return_inverse=True)
    unique = np.unique(groups)
    if len(unique) < 5:
        raise ValueError("At least five occupied spatial groups are required")
    ordered = np.random.default_rng(SPLIT_SEED).permutation(unique)
    test_groups = ordered[:max(1, round(.2 * len(ordered)))]
    test = np.isin(groups, test_groups)
    if min(np.count_nonzero(test), np.count_nonzero(~test)) < 10:
        raise ValueError("The deterministic split has insufficient data on one side")
    details = {"seed": SPLIT_SEED, "bins_per_control": bins, "train_designs": int((~test).sum()),
               "test_designs": int(test.sum()), "train_groups": len(ordered) - len(test_groups),
               "test_groups": len(test_groups)}
    return ~test, test, details


def quadratic_features(x):
    left, right = np.triu_indices(x.shape[1], k=1)
    return np.column_stack((np.ones(len(x)), x, x**2, x[:, left] * x[:, right]))


def evaluate(y, estimate):
    if estimate.shape != y.shape or not np.isfinite(estimate).all():
        raise ValueError("Held-out prediction has missing or nonfinite values")
    error = estimate - y
    selected = np.argsort(estimate, kind="stable")[:NOMINATION_BUDGET]
    best_nominated = float(y[selected].min())
    best_observed = float(y.min())
    return {"mae_ratio": float(np.abs(error).mean()), "rmse_ratio": float(np.sqrt(np.square(error).mean())),
            "p95_abs_error_ratio": float(np.quantile(np.abs(error), .95)),
            "nomination_budget": len(selected), "best_measured_nominated_ratio": best_nominated,
            "best_measured_holdout_ratio": best_observed, "nomination_regret_ratio": best_nominated - best_observed}


def fit_cohort(name, spec, stamp):
    x, y, counts = load_observations(spec)
    train, test, split = blocked_split(x, spec["bins_per_control"])
    fitted = fit_drag(x[train], y[train])
    predicted = np.asarray(fitted.predict(x[test]))
    design_train, design_test = quadratic_features(x[train]), quadratic_features(x[test])
    quadratic, *_ = np.linalg.lstsq(design_train, y[train], rcond=None)
    validation = {"geometry_holdout": split, "auxiliary": evaluate(y[test], predicted),
                  "quadratic": evaluate(y[test], design_test @ quadratic)}
    auxiliary, baseline = validation["auxiliary"], validation["quadratic"]
    use_radial_basis = (auxiliary["mae_ratio"] <= baseline["mae_ratio"]
                        and auxiliary["nomination_regret_ratio"] <= baseline["nomination_regret_ratio"])
    if use_radial_basis:
        selected_model = "quadratic_rbf"
        deployed = fit_drag(x, y)
    else:
        selected_model = "quadratic"
        coefficients, *_ = np.linalg.lstsq(quadratic_features(x), y, rcond=None)
        # The runtime basis with no RBF centers is exactly this quadratic basis.
        deployed = DragModel(x.shape[1], coefficients, np.empty((0, x.shape[1])), 1.0,
                             len(y), len(y), len(y[test]), baseline["rmse_ratio"])
    return {"schema": MODEL_SCHEMA, "cohort": name, "trained_utc": stamp, "benchmark_sha256": BENCHMARK_SHA256,
            "objective": spec["objective"], "drag_metric": "VSPAERO isolated-wing induced drag CDiw",
            "lift_targets": list(TARGETS), "lift_tolerance": LIFT_TOLERANCE,
            "reference_candidate_ids": list(spec["reference_ids"]), "reference_cdiw": list(spec["reference_drag"]),
            "controls": list(spec["controls"]), "normalization_abs_bounds_over_chord": list(spec["bounds"]),
            "source_database": str(spec["path"]), "source_pins": {str(path): digest(path) for path in spec["pins"]},
            "archive_counts": counts, "validation": validation, "use_as_prior": True,
            "selected_model": selected_model,
            "model": deployed.as_dict()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Directory for trained models and report.")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if "sources" in {part.casefold() for part in output.parts}:
        parser.error("Use a writable training artifact directory")
    if digest(BENCHMARK) != BENCHMARK_SHA256:
        parser.error("The aircraft benchmark differs from the enrolled SHA-256")
    stamp = utc()
    models = {}
    for name, spec in cohorts().items():
        artifact = fit_cohort(name, spec, stamp)
        scores = artifact["validation"]
        print(f"{name}: {artifact['archive_counts']['distinct_designs']} matched designs; "
              f"selected {artifact['selected_model']} after held-out drag-ratio MAE "
              f"{scores['auxiliary']['mae_ratio']:.6g} (RBF), {scores['quadratic']['mae_ratio']:.6g} (quadratic)",
              flush=True)
        models[name] = artifact
    if digest(BENCHMARK) != BENCHMARK_SHA256:
        raise ValueError("The benchmark changed while training")
    records = {}
    for name, artifact in models.items():
        path = output / f"{name}.json"
        save(path, artifact)
        records[name] = {"artifact": path.name, "sha256": digest(path), "objective": artifact["objective"],
                         "archive_counts": artifact["archive_counts"], "validation": artifact["validation"],
                         "use_as_prior": artifact["use_as_prior"], "selected_model": artifact["selected_model"]}
    save(output / "report.json", {
        "schema": "pavana-auxiliary-drag-training-report-v1",
        "trained_utc": stamp,
        "benchmark_sha256": BENCHMARK_SHA256,
        "scope": "Isolated-wing drag prediction only. Native confirmation and the unchanged aircraft gates are separate.",
        "cohorts": records,
    })
    print(f"Saved auxiliary model artifacts and blocked validation report to {output}", flush=True)


if __name__ == "__main__":
    main()
