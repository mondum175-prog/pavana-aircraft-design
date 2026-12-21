
"""Compare reduced steady flow states and force estimates against CFD, by held-out geometry."""
import argparse
from importlib import import_module
from pathlib import Path
import time

import numpy as np

from ps.core import digest, utc
from .auxiliary_drag_policy import BENCHMARK, POLICY
from .flow_rom import fit_rom
from .seagate_offload import write_json_durable


DATASETS = {"a71": "su2_rom_snapshots", "windai": "windai_rom_snapshots"}
OUTPUT = Path("D:/PAVANA-Archive/Research/A71-ROM-20261207")
SURVEY = "https://doi.org/10.1007/s00158-026-04310-0"


def validated(data):
    x, fields, qoi = (np.asarray(data[key], dtype=float) for key in ("x", "fields", "qoi"))
    groups = np.asarray(data["groups"]).astype(str)
    if (x.ndim != 2 or fields.ndim != 2 or qoi.shape != (len(x), 2)
            or len(fields) != len(x) or groups.shape != (len(x),)
            or not all(np.isfinite(values).all() for values in (x, fields, qoi))
            or not np.all(qoi[:, 1] > 0) or len(np.unique(groups)) < 3):
        raise ValueError("Flow ROM needs finite CFD state and CL/CD labels from at least three distinct geometries")
    return x, fields, qoi, groups


def grouped_folds(groups):
    shapes = np.unique(groups)
    rng = np.random.default_rng(71)
    for holdout in np.array_split(rng.permutation(shapes), min(5, len(shapes))):
        test = np.isin(groups, holdout)
        yield ~test, test


def summarize(fields, qoi, state, forces):
    error = forces - qoi
    return {"field_rmse": float(np.sqrt(np.mean((state - fields) ** 2))),
            "field_mae": float(np.abs(state - fields).mean()),
            "cl_mae": float(np.abs(error[:, 0]).mean()), "cl_max_abs_error": float(np.abs(error[:, 0]).max()),
            "cd_mae": float(np.abs(error[:, 1]).mean()), "cd_max_abs_error": float(np.abs(error[:, 1]).max()),
            "drag_counts_mae": float(1e4 * np.abs(error[:, 1]).mean())}


def evaluate(data, output, dataset, rank):
    x, fields, qoi, groups = validated(data)
    folds = list(grouped_folds(groups))
    variants = {}
    for nonlinear, name in ((False, "linear_pod"), (True, "quadratic_manifold")):
        state = np.empty_like(fields)
        qoi_estimates = np.empty_like(qoi)
        folds_report = []
        train_seconds = []
        inference_ns = []
        for train, test in folds:
            tick = time.perf_counter()
            model = fit_rom(x[train], fields[train], qoi[train], rank=min(rank, train.sum() - 1), nonlinear=nonlinear)
            train_seconds.append(time.perf_counter() - tick)
            state[test], qoi_estimates[test] = model.predict(x[test])
            sample = x[np.flatnonzero(test)[0]]
            tick = time.perf_counter_ns()
            for _ in range(100):
                model.predict(sample)
            inference_ns.append((time.perf_counter_ns() - tick) / 100)
            folds_report.append({"heldout_geometries": np.unique(groups[test]).tolist(), "test_cases": int(test.sum()),
                                 "rank": model.rank, **summarize(fields[test], qoi[test], state[test], qoi_estimates[test])})
        fitted = fit_rom(x, fields, qoi, rank=min(rank, len(x) - 1), nonlinear=nonlinear)
        model_file = output.with_name(f"{dataset}-{name}.npz")
        pending = model_file.with_suffix(".pending")
        try:
            with pending.open("wb") as stream:
                np.savez_compressed(stream, **fitted.as_arrays())
            pending.replace(model_file)
        finally:
            pending.unlink(missing_ok=True)
        summary = summarize(fields, qoi, state, qoi_estimates)
        summary["inference_ms_per_single_case"] = float(np.median(inference_ns) / 1e6)
        summary["cross_validation_fit_seconds"] = float(sum(train_seconds))
        summary["model_path"] = str(model_file)
        summary["model_sha256"] = digest(model_file)
        summary["folds"] = folds_report
        if dataset == "a71":
            matched = abs(qoi[:, 0] - .50) <= 1e-4
            if matched.any():
                summary["verified_matched_lift_subset"] = summarize(
                    fields[matched], qoi[matched], state[matched], qoi_estimates[matched])
                subset = summary["verified_matched_lift_subset"]
                measured, predicted = qoi[matched, 1], qoi_estimates[matched, 1]
                left, right = np.triu_indices(len(measured), 1)
                gaps = measured[left] - measured[right]
                resolved = abs(gaps) > 2e-5
                votes = np.sign(gaps[resolved]) == np.sign((predicted[left] - predicted[right])[resolved])
                subset.update(cases=int(matched.sum()), resolved_drag_pairs=int(resolved.sum()),
                              correctly_ranked_drag_pairs=int(votes.sum()),
                              selected_lowest_measured_drag=bool(measured[predicted.argmin()] <= measured.min() + 2e-5))
        variants[name] = summary

    durations = np.asarray(data.get("runtime_s", []), dtype=float)
    timed = durations[np.isfinite(durations) & (durations > 0)]
    alternative = variants["quadratic_manifold"]
    report = {"schema": "pavana-cfd-rom-benchmark-v1", "source_survey": SURVEY,
              "dataset": dataset, "geometry_count": len(np.unique(groups)), "cases": len(x),
              "state_width": fields.shape[1], "input_width": x.shape[1],
              "validation": "Whole geometries withheld from every state fit and force predictor",
              "scope": data.get("scope", "Aligned CFD surface snapshots and measured force coefficients"),
              "conditions": data.get("conditions", data.get("condition")),
              "state_variables": data.get("field_name"), "features": data.get("feature_names"),
              "sources": data.get("sources", []),
              "variants": variants,
              "runtime_note": "Warm inference latency excludes CFD data collection and refitting. Cached solver times cover completed fixed-angle probes.",
              "switch_to_rom_only": False}
    if timed.size:
        report["archived_cfd_wall_time"] = {"timed_fixed_angle_cases": int(timed.size), "median_seconds": float(np.median(timed))}
        report["measured_online_speedup"] = float(np.median(timed) * 1000 / alternative["inference_ms_per_single_case"])
    if dataset == "a71":
        report["passes_force_error_screen"] = (alternative["cl_max_abs_error"] <= 1e-4
                                                and alternative["cd_max_abs_error"] <= 2e-5)
        report["switch_basis"] = ("Screening force predictions against archive tolerances and supported geometry; "
                                  "independent CFD still supplies authoritative validation.")
    else:
        report["switch_basis"] = "The public low-Mach cohort tests transfer of the method under a separate CFD contract."
    return report


def main(argv=None):
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="a71")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--rank", type=int, default=4)
    args = parser.parse_args(argv)
    if args.rank < 1:
        parser.error("POD rank must be positive")
    expected = json.loads(POLICY.read_text(encoding="utf-8"))["benchmark_sha256"]
    if digest(BENCHMARK) != expected:
        raise ValueError("Aircraft acceptance benchmark differs from the pinned study")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{args.dataset}.json"
    started = time.perf_counter()
    data = import_module(f"integrations.{DATASETS[args.dataset]}").load_cases()
    report = evaluate(data, path, args.dataset, args.rank)
    if digest(BENCHMARK) != expected:
        raise ValueError("Aircraft acceptance benchmark changed during the ROM test")
    report["benchmark_sha256"] = expected
    report["offline_analysis_seconds_excluding_cfd_generation"] = time.perf_counter() - started
    report["updated_utc"] = utc()
    write_json_durable(path, report)
    print(path)
    for name, result in report["variants"].items():
        print(name, result["field_rmse"], result["cl_mae"], result["drag_counts_mae"], result["inference_ms_per_single_case"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
