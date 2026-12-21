"""Re-measure the trimmed-search winner on two finer meshes and score the relaxed benchmark.

Both the candidate and the published airfoil at stock twist are trimmed (wing plus
horizontal tail) on 19x49 and 25x65 with the strict residual limits.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import aircraft, benchmark, bridge
from .run_trim_search import CAMBER_LIMITS
from .safeio import save_json

MESHES = {"fine": (19, 49), "finer": (25, 65)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--viscous", type=Path, help="JSON with candidate_cd and reference_cd from SU2")
    parser.add_argument("--section", type=Path, help="coordinate file used as the wing section")
    args = parser.parse_args(argv)
    _, _, _, geometry = bridge.codex()
    ctx = bridge.context()
    best = json.loads((args.search / "status.json").read_text())["best"]
    controls = np.array(best["camber_controls_normalised"]) * CAMBER_LIMITS
    section = bridge.section_from_dat(args.section) if args.section else geometry.proposal(ctx["base"], controls)
    twist = [best["twist_deg"][s] for s in bridge.STATIONS]
    designs = {"candidate": (section, twist),
               "published-stock-twist": (bridge.reference_airfoil(), list(ctx["base_twist"]))}
    jobs = [(m, d) for m in MESHES for d in designs]
    inner = ThreadPoolExecutor(3 * len(jobs))
    with ThreadPoolExecutor(len(jobs)) as pool:
        records = dict(zip(jobs, pool.map(
            lambda job: aircraft.trim(args.out / "cases", f"{job[0]}-{job[1]}", *designs[job[1]],
                                      mesh=MESHES[job[0]], pool=inner), jobs)))
    report = {"section_file": str(args.section) if args.section else None, "scope": aircraft.__doc__.strip(), "candidate": {"camber_controls_over_chord": controls.tolist(),
              "twist_deg": dict(zip(bridge.STATIONS, twist))}, "meshes": {}}
    comparisons, converged = {}, True
    for mesh in MESHES:
        cand, ref = records[(mesh, "candidate")], records[(mesh, "published-stock-twist")]
        report["meshes"][mesh] = {"candidate": cand, "published-stock-twist": ref}
        if cand["status"] != "trimmed" or ref["status"] != "trimmed":
            converged = False
            continue
        ratios = [p["cdiw"] / q["cdiw"] for p, q in zip(cand["points"], ref["points"])]
        comparisons[mesh] = {"ratios": ratios, "mean_ratio": float(np.mean(ratios)),
                             "mean_improvement_percent": 100 * (1 - float(np.mean(ratios))),
                             "improves_at_all_lift_points": all(r < 1 for r in ratios)}
    thick = lambda s: float(np.max(np.asarray(s)[0] - np.asarray(s)[1]))
    finest = records[("finer", "candidate")] if "finer" in comparisons else records[("fine", "candidate")]
    trimmed = finest["status"] == "trimmed"
    margin = finest.get("static_margin_fraction_of_reference_chord")
    report["benchmark"] = benchmark.assess(
        comparison=comparisons.get("finer") or comparisons.get("fine"),
        mesh=comparisons if len(comparisons) == 2 else None,
        viscous=json.loads(args.viscous.read_text()) if args.viscous else None,
        thickness={"max_thickness_ratio": thick(section), "stock_max_thickness_ratio": thick(ctx["base"]),
                   "planform_unchanged": True, "note": "camber and twist only; thickness distribution and planform unchanged"},
        trim={"cm_residual": max(abs(p["cm_residual"]) for p in finest["points"]),
              "within_control_limits": all(p["within_control_limits"] for p in finest["points"]),
              "alpha_deg": [p["alpha_deg"] for p in finest["points"]],
              "tail_incidence_deg": [p["tail_incidence_deg"] for p in finest["points"]],
              "scope": "wing plus horizontal tail only; fuselage, nacelles and thrust moments are not modelled"} if trimmed else None,
        static_margin=margin if trimmed else None,
        span_m=float(ctx["ref"]["bref"]), converged=converged)
    report["static_margin_in_original_5_to_20_percent_range"] = (
        bool(aircraft.STATIC_MARGIN_RANGE[0] <= margin <= aircraft.STATIC_MARGIN_RANGE[1]) if trimmed else None)
    save_json(args.out / "benchmark_report.json", report)
    print(json.dumps(comparisons, indent=1))
    print(report["benchmark"]["counts"], report["benchmark"]["verdict"], "margin", margin)
    for g in report["benchmark"]["gates"]:
        print(" ", g["id"], g["status"], json.dumps(g["evidence"])[:200])


if __name__ == "__main__":
    raise SystemExit(main())
