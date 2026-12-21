"""Load the measured VSPAERO airfoil trials. Cohorts use different contracts and are never pooled."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np

SOURCE = Path(r"D:\PAVANA-Archive\Research\PAVANA-Pitching-20261208\pitching_trials.csv.gz")
LIMITS = {
    "two_control": (0.0075, 0.01125),
    "four_control": (0.0075, 0.01125, 0.002, 0.002),
    "six_control": (0.0015, 0.0015, 0.0075, 0.01125, 0.0015, 0.0015),
}


def load(cache_dir, source=SOURCE):
    """Return {cohort: (x normalised to [-1, 1], cdiw at CL .30/.35/.40, pitch moment delta)}."""
    cache = Path(cache_dir) / "airfoil_trials.npz"
    if cache.is_file() and cache.stat().st_mtime >= Path(source).stat().st_mtime:
        data = np.load(cache)
        return {c: (data[f"{c}_x"], data[f"{c}_y"], data[f"{c}_m"]) for c in LIMITS}
    csv.field_size_limit(10**9)
    rows = {c: ([], [], []) for c in LIMITS}
    with gzip.open(source, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            cohort = row["cohort"]
            if cohort not in rows or not row["mean_cdiw"] or not row["cdiw"]:
                continue
            try:
                x = json.loads(row["offsets_over_chord"])
                y = json.loads(row["cdiw"].replace("(", "[").replace(")", "]"))
                m = float(row["max_extra_abs_cmy"] or "nan")
            except ValueError:
                continue
            if len(x) != len(LIMITS[cohort]) or len(y) != 3:
                continue
            rows[cohort][0].append(x)
            rows[cohort][1].append(y)
            rows[cohort][2].append(m)
    out, arrays = {}, {}
    for cohort, (x, y, m) in rows.items():
        x = np.asarray(x, dtype=np.float64) / np.asarray(LIMITS[cohort])
        out[cohort] = (x, np.asarray(y, dtype=np.float64), np.asarray(m, dtype=np.float64))
        arrays.update({f"{cohort}_x": out[cohort][0], f"{cohort}_y": out[cohort][1], f"{cohort}_m": out[cohort][2]})
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **arrays)
    return out
