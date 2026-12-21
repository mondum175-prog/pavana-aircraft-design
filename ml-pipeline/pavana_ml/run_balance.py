"""Stage 3, first pass: centre-of-gravity position against trimmed drag.

The cambered wing's nose-down pitching moment has to be cancelled by the tail. Moving the
centre of gravity aft lets the wing's lift cancel part of it, so the tail carries less
download and trimmed induced drag falls; static margin falls by the same fraction of chord.
This sweeps the shift for one design and for the published airfoil at stock twist (each at
the same shift, so the comparison stays like for like) and reports drag, tail setting and
static margin, flagging the shifts that keep static margin within 5% to 20%.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import aircraft, bridge
from .run_trim_search import CAMBER_LIMITS
from .safeio import save_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mesh", type=int, nargs=2, default=(19, 49))
    parser.add_argument("--shifts", type=float, nargs="+", default=[0.0, 0.03, 0.06, 0.09, 0.11])
    args = parser.parse_args(argv)
    _, _, _, geometry = bridge.codex()
    ctx = bridge.context()
    best = json.loads((args.search / "status.json").read_text())["best"]
    designs = {
        "candidate": (geometry.proposal(ctx["base"], np.array(best["camber_controls_normalised"]) * CAMBER_LIMITS),
                      [best["twist_deg"][s] for s in bridge.STATIONS]),
        "published-stock-twist": (bridge.reference_airfoil(), list(ctx["base_twist"]))}
    pool = ThreadPoolExecutor(6)
    rows = []
    for shift in args.shifts:  # one shift at a time: the alpha sweeps are cached and shared between shifts
        records = {name: aircraft.trim(args.out / "cases", name, section, twist, mesh=tuple(args.mesh), pool=pool,
                                       cg_shift=shift) for name, (section, twist) in designs.items()}
        row = {"cg_shift_fraction_of_reference_chord": shift}
        for name, record in records.items():
            row[name] = {"status": record["status"],
                         "static_margin": record.get("static_margin_fraction_of_reference_chord"),
                         "cdiw": [p.get("cdiw") for p in record["points"]],
                         "tail_incidence_deg": [p.get("tail_incidence_deg") for p in record["points"]],
                         "alpha_deg": [p.get("alpha_deg") for p in record["points"]],
                         "within_control_limits": all(p.get("within_control_limits") for p in record["points"])}
        if all(r["status"] == "trimmed" for r in records.values()):
            ratios = [a / b for a, b in zip(row["candidate"]["cdiw"], row["published-stock-twist"]["cdiw"])]
            row["candidate_vs_published_same_cg_percent"] = 100 * (1 - float(np.mean(ratios)))
            margin = row["candidate"]["static_margin"]
            row["candidate_static_margin_in_range"] = bool(
                aircraft.STATIC_MARGIN_RANGE[0] <= margin <= aircraft.STATIC_MARGIN_RANGE[1])
        rows.append(row)
        save_json(args.out / "balance_report.json", {"scope": __doc__.strip(), "mesh": list(args.mesh), "rows": rows})
        c = row["candidate"]
        print(shift, c["status"], "margin", c["static_margin"], "cdiw", c["cdiw"], "tail", c["tail_incidence_deg"],
              "vs published", row.get("candidate_vs_published_same_cg_percent"), flush=True)
    base = rows[0]["candidate"]["cdiw"]
    for row in rows[1:]:
        if row["candidate"]["status"] == "trimmed":
            print("shift", row["cg_shift_fraction_of_reference_chord"], "own drag change %",
                  100 * (1 - float(np.mean([a / b for a, b in zip(row["candidate"]["cdiw"], base)]))))


if __name__ == "__main__":
    raise SystemExit(main())
