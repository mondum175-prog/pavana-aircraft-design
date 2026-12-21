"""Trim three wings with the horizontal tail and compare trimmed induced drag.

Designs: the twisted candidate, the best airfoil at stock twist, and the published
airfoil at stock twist (plus the published airfoil at its own best twist when given).
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import aircraft, bridge
from .safeio import save_json
from .verify_final import best_twist


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--best", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mesh", type=int, nargs=2, default=(19, 49))
    args = parser.parse_args(argv)
    stock = list(bridge.context()["base_twist"])
    designs = {"candidate": (bridge.best_airfoil(), best_twist(args.best)[0]),
               "best-airfoil-stock-twist": (bridge.best_airfoil(), stock),
               "published-stock-twist": (bridge.reference_airfoil(), stock)}
    if args.reference:
        designs["published-own-best-twist"] = (bridge.reference_airfoil(), best_twist(args.reference)[0])
    inner = ThreadPoolExecutor(3)
    with ThreadPoolExecutor(len(designs)) as outer:
        records = dict(zip(designs, outer.map(
            lambda kv: aircraft.trim(args.out / "cases", kv[0], kv[1][0], kv[1][1], mesh=tuple(args.mesh), pool=inner),
            designs.items())))
    report = {"scope": aircraft.__doc__.strip(), "mesh": list(args.mesh), "designs": records, "comparison": {}}
    base = records["published-stock-twist"]
    for name, record in records.items():
        if record["status"] == "trimmed" and base["status"] == "trimmed":
            ratios = [p["cdiw"] / q["cdiw"] for p, q in zip(record["points"], base["points"])]
            margin = record["static_margin_fraction_of_reference_chord"]
            report["comparison"][name] = {
                "trimmed_cdiw_ratio_vs_published_stock": ratios,
                "mean_improvement_percent": 100 * (1 - sum(ratios) / len(ratios)),
                "improves_at_all_lift_points": all(r < 1 for r in ratios),
                "static_margin": margin,
                "static_margin_in_range": aircraft.STATIC_MARGIN_RANGE[0] <= margin <= aircraft.STATIC_MARGIN_RANGE[1],
                "within_control_limits": all(p["within_control_limits"] for p in record["points"]),
                "tail_incidence_deg": [p["tail_incidence_deg"] for p in record["points"]],
                "alpha_deg": [p["alpha_deg"] for p in record["points"]],
                "max_abs_cm_residual": max(abs(p["cm_residual"]) for p in record["points"])}
    save_json(args.out / "trim_report.json", report)
    for name, record in records.items():
        print(name, record["status"], record.get("errors"), json.dumps(report["comparison"].get(name)))


if __name__ == "__main__":
    raise SystemExit(main())
