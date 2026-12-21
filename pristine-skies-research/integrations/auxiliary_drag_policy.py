
"""Configure A-71 drag-first acquisition without changing aircraft verification."""
from functools import lru_cache
from pathlib import Path
from warnings import warn

from ps.core import ROOT, digest, read


AUXILIARY_SOURCE = "auxiliary-drag-v1"
POLICY = ROOT / "configs/a71_auxiliary_drag.json"
BENCHMARK = ROOT.parent / "Pristine_Skies_Benchmark/benchmark.v1.json"
TRAINING_DIR = ROOT.parents[1] / "work/airfoil_tandem/auxiliary_drag_training"


@lru_cache(maxsize=1)
def drag_stage_active():
    if not POLICY.is_file():
        return False
    rule = read(POLICY)
    stage = rule["stage"]
    if rule["schema"] != "pavana-a71-auxiliary-drag-v1" or stage not in ("drag_only", "verification"):
        raise ValueError("Unrecognized A-71 auxiliary acquisition policy")
    if rule["benchmark_sha256"] != digest(BENCHMARK):
        raise ValueError("A-71 auxiliary acquisition requires the unchanged aircraft benchmark")
    return stage == "drag_only"


@lru_cache(maxsize=6)
def _load_prior(path: Path, stamp: int, cohort: str):
    from .auxiliary_drag import load_drag

    try:
        value = read(path)
        if (value["cohort"] != cohort or value["benchmark_sha256"] != read(POLICY)["benchmark_sha256"]):
            raise ValueError("Trained model metadata differs from the active acquisition policy")
        if value.get("use_as_prior") is False:
            return None
        return load_drag(value["model"])
    except (KeyError, TypeError, ValueError) as error:
        warn(f"Using matched solver results for {cohort} acquisition because its optional prior was rejected: {error}",
             stacklevel=2)
        return None


def trained_prior(cohort):
    file = TRAINING_DIR / f"{cohort}.json"
    try:
        return _load_prior(file, file.stat().st_mtime_ns, cohort)
    except (FileNotFoundError, PermissionError):
        return None


def sample_integer_trials(db, columns, limits, resolution, generation, count, cohort, *, anchor=None):
    """Train local drag updates on matched native records and propose unseen integer coordinates."""
    import numpy as np

    from .auxiliary_drag import sample_drag

    query = f"SELECT rowid,{columns},score FROM trials WHERE state='matched' AND score>0"
    recent = db.execute(query + " ORDER BY rowid DESC LIMIT 384")
    leaders = db.execute(query + " ORDER BY score,id LIMIT 96")
    measurements = sorted({row[0]: tuple(row) for group in (recent, leaders) for row in group}.values())
    dimensions = len(limits)
    scale = np.asarray(limits) * resolution
    values = np.asarray([row[1:] for row in measurements], dtype=float).reshape(-1, dimensions + 1)
    measured = values[np.isfinite(values).all(axis=1)]
    seen = np.asarray([tuple(row) for row in db.execute(f"SELECT {columns} FROM trials")],
                      dtype=float).reshape(-1, dimensions)
    points = sample_drag(measured[:, :-1] / scale, measured[:, -1], seen=seen / scale,
                         count=count, seed=generation, quantum=1. / scale, anchor=anchor,
                         prior=trained_prior(cohort))
    return [tuple(map(int, row)) for row in np.rint(points * scale)]
