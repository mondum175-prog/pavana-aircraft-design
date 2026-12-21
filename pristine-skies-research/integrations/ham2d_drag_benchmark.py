"""Set the fixed-lift reference for the Wind AI Bench HAM2D transition archive."""

import argparse
from pathlib import Path

import numpy as np

from ps.core import ROOT, digest, save
from .airfoil_data_subsonic import ALPHA as SOURCE_ALPHA


ARCHIVE = ROOT.parents[1] / "work/airfoil_tandem/subsonic/ham2d_transition.npz"
ARCHIVE_SHA256 = "01779c345344c9a9b5499b4456b422d106df3fba4bb6c9242718d5b6631a3eaf"
NATIVE_SOURCE = ARCHIVE.with_name("ham2d_transition_source_subset.npz")
NATIVE_SOURCE_SHA256 = "428d0aeebf59a438a51d92886a232778ccbdd02d4645b7ec36ff2f70945803bf"
OUTPUT = ROOT / "artifacts/airfoil_tandem/ham2d_drag_challenge"
REYNOLDS = (3_000_000, 6_000_000, 9_000_000)
LIFT = (0.30, 0.35, 0.40)
ALPHA = np.arange(-4.0, 7.0)
MACH = 0.10
PITCH_LIMIT = 0.005


def matched_polar(alpha, values):
    """Interpolate only between adjacent points on a unique rising lift branch."""
    if not np.isfinite(values).all() or not (values[:, 1] > 0).all():
        return None
    lift = values[:, 0]
    points = []
    for target in LIFT:
        cross = np.flatnonzero((lift[:-1] <= target) & (target < lift[1:]))
        if len(cross) != 1:
            return None
        j = int(cross[0])
        weight = (target - lift[j]) / (lift[j + 1] - lift[j])
        cd, cm = values[j, 1:] + weight * (values[j + 1, 1:] - values[j, 1:])
        points.append({"cl": target, "cd": float(cd), "cm": float(cm),
                       "alpha_deg": float(alpha[j] + weight * (alpha[j + 1] - alpha[j])),
                       "alpha_bracket_deg": alpha[j:j + 2].tolist()})
    return points


def ranked_archive():
    if digest(ARCHIVE) != ARCHIVE_SHA256:
        raise ValueError("HAM2D archive checksum changed")
    with np.load(ARCHIVE, allow_pickle=False) as data:
        if (tuple(data["condition_names"]) != ("alpha_deg", "reynolds", "mach")
                or tuple(data["output_names"]) != ("cl", "cd", "cm")):
            raise ValueError("HAM2D archive columns differ from the benchmark")
        groups, shapes, source = (data[name] for name in ("group_ids", "shapes", "source_shape_index"))
        conditions, results = data["conditions"], data["outputs"]
        _, indices = np.unique(groups, return_inverse=True)
        order = np.argsort(indices, kind="stable")
        boundaries = np.flatnonzero(np.diff(indices[order])) + 1
        result = []
        for rows in np.split(order, boundaries):
            points = []
            for re in REYNOLDS:
                mask = (conditions[rows, 1] == re) & (conditions[rows, 2] == MACH)
                matching = rows[mask & np.isin(conditions[rows, 0], ALPHA)]
                matching = matching[np.argsort(conditions[matching, 0])]
                if not np.array_equal(conditions[matching, 0], ALPHA):
                    break
                polar = matched_polar(ALPHA, results[matching])
                if polar is None:
                    break
                points.extend({"reynolds": re, **point} for point in polar)
            if len(points) != len(REYNOLDS) * len(LIFT):
                continue
            head = rows[0]
            shape = shapes[head]
            identifier = str(groups[head])
            result.append({"geometry": identifier, "source_shape_index": int(source[head]),
                           "max_thickness_over_chord": float(np.max(shape[0] - shape[1])),
                           "mean_cd": float(np.mean([point["cd"] for point in points])), "points": points})
    result.sort(key=lambda row: (row["mean_cd"], row["geometry"]))
    if not result:
        raise ValueError("No HAM2D geometry has the complete fixed-lift grid")
    return len(boundaries) + 1, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    total, ranked = ranked_archive()
    best = ranked[0]
    if digest(NATIVE_SOURCE) != NATIVE_SOURCE_SHA256:
        raise ValueError("HAM2D native coordinate source checksum changed")
    args.output.mkdir(parents=True, exist_ok=True)
    reference = args.output / "archive-reference.dat"
    seed = best["points"][len(best["points"]) // 2]
    alpha = min(seed["alpha_bracket_deg"], key=lambda angle: abs(angle - seed["alpha_deg"]))
    alpha_index = int(np.flatnonzero(SOURCE_ALPHA == alpha)[0])
    with np.load(NATIVE_SOURCE, allow_pickle=False) as native:
        outline = native["landmarks"][best["source_shape_index"]]
        np.savetxt(reference, outline, fmt="%.17g", header=best["geometry"], comments="")
        cl, cd, cm = native["labels"][best["source_shape_index"], REYNOLDS.index(seed["reynolds"]), alpha_index]
    report = {"schema": "pavana-ham2d-fixed-lift-drag-v1", "source": "https://doi.org/10.25984/2222586",
              "archive_sha256": ARCHIVE_SHA256, "mach": MACH, "reynolds": list(REYNOLDS), "lift": list(LIFT),
              "native_source_sha256": NATIVE_SOURCE_SHA256, "reference_geometry_file": reference.name,
              "reference_geometry_sha256": digest(reference),
              "pitch_max_extra_absolute_cm": PITCH_LIMIT, "alpha_bracket_domain_deg": ALPHA.tolist(),
              "score": "Equal-weight mean 2D total drag coefficient at nine fixed-lift conditions",
              "screened_geometry_count": total, "complete_geometry_count": len(ranked),
              "best": best, "top_five": ranked[:5],
              "candidate_requirements": ["Same Mach, Reynolds, lift, viscous and transition settings for both shapes",
                  "Keep at least the reference maximum thickness-to-chord ratio",
                  "Lower mean drag without increased drag at any of the nine points, beyond numerical uncertainty",
                  "At every point extra absolute pitching moment coefficient at most 0.005 with identical moment reference"],
              "scope": "Archive baseline interpolated on the rising lift branch. Matched, converged CFD is required on both geometries before an aerodynamic win.",
              "verified_candidate_win": False, "native_solver_calls": 0}
    save(args.output / "baseline.json", report)
    save(args.output / "tandem-request.json", {
        "conditions": {"alpha_deg": alpha, "reynolds": seed["reynolds"], "mach": MACH},
        "targets": {"cl": float(cl), "cd": float(cd * .98), "cm": float(cm)},
    })
    print(f"{best['geometry']}: mean CD {best['mean_cd']:.8f} across nine conditions ({len(ranked)}/{total} shapes)")


if __name__ == "__main__":
    main()
