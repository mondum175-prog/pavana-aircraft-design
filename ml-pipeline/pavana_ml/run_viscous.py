"""Viscous (SU2 RANS) section check of the trimmed-search airfoil against the published airfoil.

Uses the original project's 2D section pipeline unchanged (same mesher, solver deck and
matched-lift controller: Mach 0.72, Re 5.4e6, section CL 0.50), run for both sections in
one local folder so the comparison is like for like. Scope: 2D section drag only.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import bridge
from .run_trim_search import CAMBER_LIMITS
from .safeio import save_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tools", type=Path, required=True, help="folder holding SU2 and gmsh copies")
    parser.add_argument("--mesh-scale", type=float, default=1.0, help="0.5 to 1; smaller is a finer SU2 mesh")
    parser.add_argument("--published-file", type=Path, help="original published section file (Selig, one header line)")
    parser.add_argument("--timeout", type=int, default=840, help="seconds allowed per SU2 probe")
    args = parser.parse_args(argv)
    core, study, _, geometry = bridge.codex()
    from integrations import airfoil_viscous_research as su2
    su2.INSTALL = args.tools / "SU2-8.6.0-win64-omp/SU2_CFD.exe"
    su2.MESHER = args.tools / "gmsh-4.15.2/gmsh.exe"
    original_run = su2.run_su2
    su2.run_su2 = lambda store, attempt, candidate, point, timeout=840: original_run(
        store, attempt, candidate, point, timeout=max(timeout, args.timeout))
    if not su2.INSTALL.is_file() or not su2.MESHER.is_file():
        raise SystemExit("SU2 or gmsh not found in the tools folder")
    ctx = bridge.context()
    best = json.loads((args.search / "status.json").read_text())["best"]
    sections = {"candidate": geometry.proposal(ctx["base"], np.array(best["camber_controls_normalised"]) * CAMBER_LIMITS),
                "published": bridge.reference_airfoil(), "stock-a71": ctx["base"]}
    args.out.mkdir(parents=True, exist_ok=True)
    target = su2.COMPUTATIONAL_POINTS["cruise"]

    def solve(item):
        name, section = item
        section = np.asarray(section, dtype=float)
        path = args.out / f"{name}.dat"
        if name == "published" and args.published_file:
            path.write_bytes(args.published_file.read_bytes())
        else:
          np.savetxt(path, np.column_stack((np.r_[study.X[::-1], study.X[1:]], np.r_[section[0, ::-1], section[1, 1:]])),
                   fmt="%.10f", header=name, comments="")
        candidate = {"candidate": name, "section": path, "section_sha256": core.digest(path)}
        receipt = su2.evaluate(args.out, candidate, "cruise", target, mesh_scale=args.mesh_scale, resume_interrupted=True)
        if receipt is None:
            description = {"revision": su2.REVISION, "sha256": candidate["section_sha256"], "point": target}
            if args.mesh_scale != 1.0:
                description["mesh_scale"] = args.mesh_scale
            key = core.identity(description)
            receipt = json.loads((args.out / "a71-sections" / key / "cruise/result.json").read_text())
        return name, receipt

    with ThreadPoolExecutor(len(sections)) as pool:
        receipts = dict(pool.map(solve, sections.items()))
    report = {"scope": __doc__.strip(), "condition": target, "receipts": receipts}
    ok = all(r["status"] == "section_screen_met" for r in receipts.values())
    if ok:
        cd = {k: r["history"]["cd"] for k, r in receipts.items()}
        report.update(candidate_cd=cd["candidate"], reference_cd=cd["published"], stock_cd=cd["stock-a71"],
                      candidate_vs_published_percent=100 * (1 - cd["candidate"] / cd["published"]),
                      cm_quarter_chord={k: r["history"]["cmz_quarter_chord"] for k, r in receipts.items()})
    save_json(args.out / "viscous_report.json", report)
    for name, r in receipts.items():
        print(name, r["status"], r.get("blocker"), {k: r.get("history", {}).get(k) for k in ("cl", "cd", "alpha_deg", "cmz_quarter_chord")})
    print({k: v for k, v in report.items() if k.endswith(("_cd", "_percent"))})


if __name__ == "__main__":
    raise SystemExit(main())
