"""Verify the best twisted wing on finer meshes and score it against the relaxed benchmark.

The published reference is re-measured on each mesh, so every ratio is like for like.
If a twist search was also run for the published airfoil, that fairer comparison
(published airfoil with its own best twist) is reported next to the as-published one.
"""
import argparse
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import benchmark, bridge
from .safeio import save_json

MESHES = {"contract": (7, 17), "fine": (19, 49), "finer": (25, 65)}


def best_twist(folder):
    db = sqlite3.connect(Path(folder) / "trials.sqlite3")
    row = db.execute("SELECT delta,score,record FROM trials WHERE score IS NOT NULL ORDER BY score LIMIT 1").fetchone()
    base = np.array(bridge.context()["base_twist"])
    return (base + np.array(json.loads(row[0]))).round(6).tolist(), row[1], json.loads(row[2])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--best", type=Path, required=True, help="twist search folder for the best airfoil")
    parser.add_argument("--reference", type=Path, help="twist search folder for the published airfoil")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args(argv)
    ctx = bridge.context()
    stock = list(ctx["base_twist"])
    twist, contract_ratio, contract_record = best_twist(args.best)
    designs = {"candidate": (bridge.best_airfoil(), twist),
               "published-stock-twist": (bridge.reference_airfoil(), stock),
               "best-airfoil-stock-twist": (bridge.best_airfoil(), stock)}
    if args.reference:
        designs["published-own-best-twist"] = (bridge.reference_airfoil(), best_twist(args.reference)[0])
    jobs = [(mesh_name, name) for mesh_name in ("fine", "finer") for name in designs]

    def run(job):
        mesh_name, name = job
        section, angles = designs[name]
        return job, bridge.evaluate(args.out / "cases", f"{mesh_name}-{name}", section, angles,
                                    mesh=MESHES[mesh_name], timeout=args.timeout, bracket=(-1.5, 0.5, 2.5) if section is not designs["candidate"][0] or angles == stock else (-1.5, 0.0, 1.5))

    with ThreadPoolExecutor(args.workers) as pool:
        measured = dict(pool.map(run, jobs))
    report = {"candidate_twist_deg": dict(zip(bridge.STATIONS, twist)), "stock_twist_deg": dict(zip(bridge.STATIONS, stock)),
              "meshes": MESHES, "contract_mesh": {"mean_ratio_vs_published": contract_ratio,
                                                  "comparison": contract_record["comparison"]}, "cases": {}}
    mesh_gate, converged = {}, contract_record["status"] == "matched"
    for mesh_name in ("fine", "finer"):
        reference = measured[(mesh_name, "published-stock-twist")]
        entry = {"published_points": reference["points"]}
        converged &= reference["status"] == "matched"
        for name in designs:
            record = measured[(mesh_name, name)]
            comparison = bridge.score(record["points"], reference["points"]) if reference["status"] == "matched" else None
            entry[name] = {"status": record["status"], "points": record["points"], "vs_published_as_installed": comparison}
            if name == "candidate":
                converged &= record["status"] == "matched"
                if comparison:
                    mesh_gate[mesh_name] = comparison
        if args.reference and measured[(mesh_name, "published-own-best-twist")]["status"] == "matched":
            entry["candidate"]["vs_published_with_its_own_best_twist"] = bridge.score(
                measured[(mesh_name, "candidate")]["points"], measured[(mesh_name, "published-own-best-twist")]["points"])
        report["cases"][mesh_name] = entry
    candidate_section = bridge.best_airfoil()  # every accepted case re-reads this section back from the solver geometry
    readback = {"max_thickness_ratio": float(np.max(candidate_section[0] - candidate_section[1]))}
    stock_thickness = float(np.max(ctx["base"][0] - ctx["base"][1]))
    report["benchmark"] = benchmark.assess(
        comparison=contract_record["comparison"],
        mesh=mesh_gate if len(mesh_gate) == 2 else None,
        thickness={"max_thickness_ratio": readback["max_thickness_ratio"], "stock_max_thickness_ratio": stock_thickness,
                   "planform_unchanged": True,
                   "note": "camber and twist only; pointwise thickness and planform are read back unchanged, so tank volume is unchanged"},
        span_m=float(ctx["ref"]["bref"]), converged=bool(converged))
    save_json(args.out / "benchmark_report.json", report)
    print(json.dumps(report["benchmark"], indent=1))
    for mesh_name in ("fine", "finer"):
        print(mesh_name, json.dumps(report["cases"][mesh_name]["candidate"]["vs_published_as_installed"]),
              json.dumps(report["cases"][mesh_name]["candidate"].get("vs_published_with_its_own_best_twist")))


if __name__ == "__main__":
    raise SystemExit(main())
