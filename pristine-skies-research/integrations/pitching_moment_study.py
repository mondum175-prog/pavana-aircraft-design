"""Read-only replay of the archived A-71 pitching-moment screening evidence."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import csv
import gzip
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path("D:/PAVANA-Archive/Research")
EVIDENCE = ARCHIVE / "PAVANA-Competition-20261208/dataset/aerodynamics"
OUT = ARCHIVE / "PAVANA-Pitching-20261208"
ROM = ARCHIVE / "A71-ROM-20261207"
APPROVED = 0.005
CAPS = (APPROVED, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045)
BENCHMARK_SHA256 = "7a289e2a62f1f328b9ddbaaabe91e27f00d5b6a9335149cf78842f0ecf4504ae"
CASE_FIELDS = (
    "cohort", "id", "source_state", "source_error", "archive_classification", "geometry_sha256",
    "offsets_over_chord", "trial_result_sha256", "condition_contract",
    "target_cl", "actual_cl", "alpha_deg", "mach", "reynolds_reference",
    "cdiw", "cmy", "mean_cdiw", "mean_cl_over_cdiw", "mean_improvement_percent",
    "max_extra_abs_cmy", "absolute_fixed_target_deviation",
    "lower_bound_shortfall_relative_to_stock", "max_absolute_change_from_stock",
    "approved_cap", "approved_pitch_eligible", "approved_pitch_violation",
    "point_statuses", "native_receipt_paths", "native_receipt_sha256",
    "pressure_distribution", "flow_separation", "coefficient_uncertainty", "aircraft_trim",
)
SOURCES = {
    "adodg": "https://sites.google.com/view/mcgill-computational-aerogroup/adodg",
    "adodg_case2_original": "https://drive.google.com/file/d/13uJ_KxpPqGuCBs5KxCy08EUcz71wqXWE/view",
    "case2_paper": "https://fun3d.larc.nasa.gov/papers/aiaa-2015-0265.pdf#page=11",
    "case2_moment_reference": "https://eprints.soton.ac.uk/435866/1/Final_Thesis_GuangdaYang.pdf#page=116",
    "michigan": "https://doi.org/10.2514/1.C037365",
    "michigan_full_text": "https://www.researchgate.net/publication/384397082_Airfoil_Separation_Constraint_Formulation_for_Aerodynamic_Shape_Optimization",
    "su2": "https://doi.org/10.2514/6.2018-0412",
    "chen": "https://doi.org/10.2514/1.C033328",
    "chen_full_text": "https://deepblue.lib.umich.edu/bitstream/handle/2027.42/140507/6.2015-1718.pdf",
    "rom": "https://doi.org/10.1007/s00158-026-04310-0",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path, value):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        handle.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def key(row):
    return row["cohort"], row["trial_id"]


def read_gzip(path):
    with gzip.open(path, mode="rt", encoding="utf-8-sig") as handle:
        yield from csv.DictReader(handle)


def verified_inputs(root):
    manifest = load(root / "manifest.json")
    names = (
        "native_trials.csv.gz", "native_points.csv.gz", "native_two_control_contract.json",
        "native_four_control_contract.json", "native_six_control_reference.json",
        "aircraft_benchmark.json", "a71_native_dispatch_a71-baseline-evaluation.json",
        "su2_result_receipts.csv.gz",
    )
    table = {name: digest(root / name) for name in names}
    for name, sha in table.items():
        if sha != manifest["files"][name]["sha256"]:
            raise ValueError(f"Archive digest mismatch for {name}")
    if table["aircraft_benchmark.json"] != BENCHMARK_SHA256:
        raise ValueError("Unexpected full-aircraft benchmark")
    return manifest, table


def matched_archive(root, output, manifest):
    legacy = load(root / "native_two_control_contract.json")
    expanded = load(root / "native_four_control_contract.json")
    spanwise = load(root / "native_six_control_reference.json")
    contract = spanwise["native_contract"]
    reference = contract["reference"]
    points = tuple(legacy["lift_targets"])
    if not (expanded["legacy_contract"] == legacy and tuple(contract["target_cl"]) == points
            and contract["mesh"] == legacy["mesh"]
            and contract["lift_tolerance"] == legacy["lift_tolerance"]
            and contract["model_sha256"] == legacy["lineage"]["model_sha256"]
            and contract["reference_deck_sha256"] == legacy["lineage"]["ref_sha256"]
            and contract["vspscript_sha256"] == legacy["lineage"]["vspscript_sha256"]
            and contract["vspaero_sha256"] == legacy["lineage"]["vspaero_sha256"]
            and expanded["flight_conditions"] == reference
            and contract["wake"] == {"nodes": legacy["wake_nodes"], "iterations": legacy["wake_iterations"],
                                    "relaxation": legacy["wake_relaxation"]}
            and legacy["pitch_preference"] == spanwise["pitch_preference_max_extra_abs_cmy"] == APPROVED):
        raise ValueError("Native aerodynamic contracts no longer identify the same screening setup")
    stock = tuple(row["cmy"] for row in spanwise["baseline"]["points"])
    section = tuple(row["cdiw"] for row in expanded["baseline_points"])
    method_ids = {row["lane"]: row["contract_sha256"] for row in manifest["native_sources"]}
    ledgers = groupby(read_gzip(root / "native_points.csv.gz"), key=key)
    point_key, case_points = next(ledgers, (None, ()))
    cases = []
    states = Counter()
    pending_file = output / "pitching_trials.csv.gz.pending"
    with gzip.open(pending_file, "wt", encoding="utf-8", newline="", compresslevel=3) as handle:
        writer = csv.DictWriter(handle, CASE_FIELDS)
        writer.writeheader()
        for row in read_gzip(root / "native_trials.csv.gz"):
            identity = key(row)
            if identity == point_key:
                group = sorted(case_points, key=lambda item: int(item["point_index"]))
                point_key, case_points = next(ledgers, (None, ()))
            else:
                group = []
            states[row["state"]] += 1
            raw = {
                "cohort": identity[0], "id": identity[1], "source_state": row["state"], "source_error": row["error"],
                "archive_classification": "source_failed_or_unmatched",
                "geometry_sha256": row["geometry_sha256"], "offsets_over_chord": row["offsets_over_chord"],
                "trial_result_sha256": row["result_json_sha256"], "approved_cap": APPROVED,
                "point_statuses": json.dumps([item["point_status"] for item in group]),
                "native_receipt_paths": json.dumps([item["native_receipt_path"] for item in group]),
                "native_receipt_sha256": json.dumps([item["native_receipt_sha256"] for item in group]),
            }
            if row["state"] == "matched":
                if (tuple(float(item["target_cl"]) for item in group) != points
                        or any(item["condition_contract"] != method_ids[identity[0]]
                               or item["point_status"] != "matched" or item["numerical_pass"] == "False"
                               for item in group)):
                    raise ValueError(f"Archived matched trial does not reproduce {identity}")
                cd, cm, cl, alpha = (tuple(float(item[name]) for item in group)
                                     for name in ("cdiw", "cmy", "actual_cl", "alpha_deg"))
                if (not all(math.isfinite(x) for x in (*cd, *cm, *cl, *alpha))
                        or min(cd) <= 0 or max(abs(x - y) for x, y in zip(cl, points)) > contract["lift_tolerance"]):
                    raise ValueError(f"Invalid matched numerical history {identity}")
                penalty = max(abs(x) - abs(y) for x, y in zip(cm, stock))
                if abs(penalty - float(row["added_abs_cmy"])) > 1e-12:
                    raise ValueError(f"Pitch penalty could not be reproduced for {identity}")
                raw.update({
                    "archive_classification": "archived_isolated_wing_screen",
                    "condition_contract": method_ids[identity[0]], "target_cl": points, "actual_cl": cl,
                    "alpha_deg": alpha, "mach": reference["MachStart"], "reynolds_reference": reference["ReCref"],
                    "cdiw": cd, "cmy": cm, "mean_cdiw": mean(cd),
                    "mean_cl_over_cdiw": mean(lift / drag for lift, drag in zip(cl, cd)),
                    "mean_improvement_percent": 100 * (1 - mean(x / y for x, y in zip(cd, section))),
                    "max_extra_abs_cmy": penalty,
                    "absolute_fixed_target_deviation": max(abs(x - stock[1]) for x in cm),
                    "lower_bound_shortfall_relative_to_stock": max(y - x for x, y in zip(cm, stock)),
                    "max_absolute_change_from_stock": max(abs(x - y) for x, y in zip(cm, stock)),
                    "approved_pitch_eligible": penalty <= APPROVED,
                    "approved_pitch_violation": max(0, penalty - APPROVED),
                })
                keep = ("id", "cohort", "mean_improvement_percent", "mean_cdiw", "mean_cl_over_cdiw",
                        "max_extra_abs_cmy", "absolute_fixed_target_deviation",
                        "lower_bound_shortfall_relative_to_stock", "max_absolute_change_from_stock",
                        "approved_pitch_eligible", "cmy")
                cases.append({k: raw[k] for k in keep})
            writer.writerow(raw)
        if point_key is not None:
            raise ValueError(f"Native point rows could not be linked to trials from {point_key}")
    pending_file.replace(output / "pitching_trials.csv.gz")
    return cases, dict(states), contract, stock, section


def best(cases):
    return max(cases, key=lambda row: row["mean_improvement_percent"], default=None)


def sensitivity(cases):
    methods = {
        "A_existing_absolute_magnitude_increase": "max_extra_abs_cmy",
        "B_fixed_single_target_at_stock_midpoint": "absolute_fixed_target_deviation",
        "C_stock_relative_lower_bound_per_point": "lower_bound_shortfall_relative_to_stock",
        "D_stock_relative_bilateral_envelope_per_point": "max_absolute_change_from_stock",
    }
    sweeps = []
    for method, metric in methods.items():
        for cap in CAPS:
            eligible = [row for row in cases if row[metric] <= cap]
            sweeps.append({
                "method": method, "cap": cap, "eligible": len(eligible),
                "eligible_beating_reference": sum(row["mean_improvement_percent"] > 0 for row in eligible),
                "best": best(eligible),
                "status": "approved_screen" if method.startswith("A_") and cap == APPROVED else "research_only",
            })
    sweeps.append({"method": "F_unconstrained_retrospective_control", "cap": None, "eligible": len(cases),
                   "eligible_beating_reference": sum(row["mean_improvement_percent"] > 0 for row in cases),
                   "best": best(cases), "status": "research_only"})
    return sweeps


def frontier(cases):
    leading = float("-inf")
    points = []
    for row in sorted(cases, key=lambda case: (case["max_extra_abs_cmy"], -case["mean_improvement_percent"])):
        if row["mean_improvement_percent"] > leading:
            leading = row["mean_improvement_percent"]
            points.append(row)
    return points


def su2_evidence(root, output):
    finite = []
    all_rows = []
    for row in read_gzip(root / "su2_result_receipts.csv.gz"):
        entry = dict(row)
        if row["status"] == "section_screen_met":
            receipt = Path(row["result_receipt"])
            if not receipt.is_file() or digest(receipt) != row["result_receipt_sha256"]:
                raise ValueError(f"Section receipt identity missing or changed for {row['candidate']}")
            measured = load(receipt)
            entry["measurement"] = measured["history"]
            entry["separation"] = measured.get("separation")
            entry["mesh_quality"] = measured["mesh_quality"]
            if (row["point"] == "cruise" and load_condition(row) == (0.72, 5_400_000, 0.5)
                    and row["matched_section_lift"] == row["steady_screen"] == "True"):
                finite.append(entry)
        all_rows.append(entry)
    save(output / "su2_receipts.json", all_rows)
    baseline = next(row for row in finite if row["candidate"] == "section-11")
    winner = min(finite, key=lambda row: row["measurement"]["cd"])
    return {"matched_cruise_receipts": len(finite), "unique_geometries": len({x["section_sha256"] for x in finite}),
            "baseline": baseline, "lowest_drag": winner,
            "improvement_percent": 100 * (1 - winner["measurement"]["cd"] / baseline["measurement"]["cd"]),
            "high_lift_accepted": sum(row["status"] == "section_screen_met" and row["point"] != "cruise"
                                      for row in all_rows),
            "moment_reference": "Native SU2 CMz, quarter-chord, separate from native isolated-wing CMy",
            "source": "Single-mesh SU2 RANS SA receipts. Final-window spread is a numerical diagnostic rather than an uncertainty bound."}


def load_condition(row):
    condition = json.loads(row["physical_condition_json"])
    return condition["mach"], condition["reynolds"], condition["target_cl"]


def rom_evidence(root):
    profiles = {}
    for name in ("a71", "windai"):
        path = root / (name + ".json")
        receipt = load(path)
        if receipt["benchmark_sha256"] != BENCHMARK_SHA256:
            raise ValueError(f"ROM {name} belongs to another benchmark")
        names = ("field_rmse", "field_mae", "cl_mae", "cl_max_abs_error", "cd_mae",
                 "cd_max_abs_error", "drag_counts_mae", "verified_matched_lift_subset")
        profiles[name] = {"receipt": str(path), "sha256": digest(path), "cases": receipt["cases"],
                          "geometry_count": receipt["geometry_count"], "validation": receipt["validation"],
                          "conditions": receipt["conditions"],
                          "variants": {variant: {key: summary[key] for key in names if key in summary}
                                       for variant, summary in receipt["variants"].items()},
                          "pitch_mae": None, "pitch_rmse": None, "pitch_max_abs_error": None,
                          "pitch_bias": None, "constraint_classification_accuracy": None}
    return {"status": "pitch_labels_not_validated", "a71_profile": profiles["a71"], "windai_profile": profiles["windai"],
            "note": "Whole-geometry holdouts report Cp, CL and CD. A calibrated signed pitching moment and a constraint error bound are absent."}


def make_plots(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    samples = summary["pareto_frontier"]
    su2 = [r for r in load(output / "su2_receipts.json") if r.get("measurement") and r["point"] == "cruise"
           and load_condition(r) == (0.72, 5_400_000, 0.5) and r["matched_section_lift"] == r["steady_screen"] == "True"]
    approved = summary["provisional_envelope"]["approved_native_max_extra_abs_cmy"]

    fig, ax = plt.subplots(figsize=(7.4, 4.6), layout="constrained")
    ax.plot([r["max_extra_abs_cmy"] for r in samples], [r["mean_improvement_percent"] for r in samples],
            color="#156C70", linewidth=2.2)
    ax.axvline(approved, color="#91451D", linestyle="--", label="Current production preference")
    ax.axhline(0, color="#6A7177", linewidth=.8)
    ax.set(xlabel="Maximum increase in |CMy| from stock at matched lift", ylabel="Induced drag improvement over Section-11 (%)",
           title="A-71 isolated-wing pitching-moment trade-off")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=.19)
    fig.savefig(output / "pitch_drag_pareto.svg")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.6), layout="constrained")
    ax.scatter([x["measurement"]["cmz_quarter_chord"] for x in su2],
               [x["measurement"]["cl"] / x["measurement"]["cd"] for x in su2],
               color="#156C70", alpha=.72)
    ax.set(xlabel="Native SU2 quarter-chord CMz", ylabel="Section lift-to-drag ratio",
           title="Single-mesh SU2 cruise comparison at Mach 0.72")
    ax.grid(alpha=.19)
    fig.savefig(output / "su2_lift_drag_vs_pitch.svg")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.6), layout="constrained")
    methods = dict(zip(("A_", "B_", "C_", "D_"), ("Existing metric", "Fixed target", "Lower bound", "Two-sided envelope")))
    for prefix, label in methods.items():
        rows = [x for x in summary["constraint_sensitivity"] if x["method"].startswith(prefix) and x["best"]]
        ax.plot([x["cap"] for x in rows], [x["best"]["mean_improvement_percent"] for x in rows],
                marker="o", markersize=3, linewidth=1.5, label=label)
    ax.axvline(approved, color="#91451D", linestyle="--", linewidth=1)
    ax.axhline(0, color="#6A7177", linewidth=.8)
    ax.set(xlabel="Research bound or tolerance in native CMy units", ylabel="Best induced drag improvement over Section-11 (%)",
           title="Sensitivity of archived A-71 results to pitching constraints")
    ax.legend(frameon=False)
    ax.grid(alpha=.19)
    fig.savefig(output / "constraint_relaxation.svg")
    plt.close(fig)


def run(args):
    manifest, hashes = verified_inputs(args.evidence)
    args.output.mkdir(parents=True, exist_ok=True)
    cases, states, contract, stock, section = matched_archive(args.evidence, args.output, manifest)
    accepted = [row for row in cases if row["approved_pitch_eligible"]]
    selected = best(accepted)
    unrestricted = best(cases)
    aircraft = load(args.evidence / "a71_native_dispatch_a71-baseline-evaluation.json")
    frozen = load(args.evidence / "aircraft_benchmark.json")["requirements"]
    gate_names = ("mass_CG", "trim_control", "stability_control_margins", "structural_complete_cases",
                  "numerical_validation", "propulsion", "mission", "fuel_accounting")
    summary = {
        "schema": "pavana-pitching-study-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": "Read-only archive reanalysis of matched isolated-wing and sectional CFD screens.",
        "benchmark_sha256": BENCHMARK_SHA256, "input_sha256": hashes, "literature_sources": SOURCES,
        "archive_counts": {"trial_rows": sum(states.values()), "source_states": states,
                           "matched_complete": len(cases), "eligible_approved": len(accepted),
                           "eligible_beating_reference": sum(row["mean_improvement_percent"] > 0 for row in accepted)},
        "native_reference": {"contract": contract, "stock_cmy": stock, "section_11_cdiw": section,
                             "fixed_target_cmy": stock[1],
                             "recorded_cmy_range": [min(min(row["cmy"]) for row in cases),
                                                    max(max(row["cmy"]) for row in cases)]},
        "native_leaders": {"best_unrestricted": unrestricted, "best_approved": selected},
        "constraint_sensitivity": sensitivity(cases),
        "pareto_frontier": frontier(cases),
        "method_E_full_aircraft": {"status": "blocked_by_aircraft_evidence", "values": None},
        "sectional_cruise": su2_evidence(args.evidence, args.output),
        "aircraft_gate_status": {name: aircraft["results"][name] for name in gate_names},
        "aircraft_requirements": {name: frozen[name] for name in gate_names},
        "provisional_envelope": {
            "status": "blocked_by_aircraft_evidence",
            "approved_native_max_extra_abs_cmy": APPROVED,
            "reference": "Isolated A-71 stock wing at matched CL under the recorded native reference",
            "distinct_aircraft_conditions": True,
            "flight_conditions": [{"name": name, "cmy_min": None, "cmy_max": None, "status": "missing_aircraft_evidence"}
                                  for name in ("takeoff", "cruise", "approach", "landing")],
        },
        "rom": rom_evidence(args.rom),
        "blocked_plots": {
            "section_drag_vs_trimmed_aircraft_drag": "Missing sectional-to-aircraft geometry linkage, matched aircraft trim and full drag accounting",
            "static_margin_vs_cg": "Missing verified load/CG ledger and aircraft neutral point across configurations",
            "pitch_moment_vs_stabilizer_force": "Missing calibrated tail effectiveness, lever arm and surface-authority evidence",
        },
        "reinforcement_learning_comparison": {
            "status": "no_matched_on_policy_comparison",
            "basis": "Archived native guided-search and aerodynamic screening records support a retrospective constraint comparison. A matched-budget independent RL rollout cohort and comparable reward progression are absent.",
        },
        "validated_for_production_adoption": False,
    }
    if args.plots:
        make_plots(summary, args.output)
    manifest_path = args.output / "study_summary.json"
    save(manifest_path, summary)
    print(f"Matched {len(cases):,} | approved pitch {len(accepted):,} | "
          f"best approved {selected['mean_improvement_percent']:.5g}% | "
          f"best unrestricted {unrestricted['mean_improvement_percent']:.5g}%")
    print(manifest_path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--rom", type=Path, default=ROM)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--plots", action="store_true", help="Render three evidence-backed figures with matplotlib")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

