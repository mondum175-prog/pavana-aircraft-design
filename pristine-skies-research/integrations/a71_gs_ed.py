"""Use the winning GS-ED/CMA-ES policy in A-71's measured two-control domain."""

from contextlib import closing
from datetime import datetime, timezone
from functools import lru_cache
import json

import numpy as np
import torch

from ps.core import ROOT, digest, identity, read
from . import vspaero_airfoil_study as study
from .a71_dispatch import read_state
from .airfoil_fivefold import normalizers
from .airfoil_tandem import resample
from .gs_ed import GaussianSurrogate
from .gs_ed_fivefold import OUTPUT, SUMMARY


FAMILY = "vspaero-native"
SOURCE = "gs-ed-risk-cma30"
QUANTA = 1_000_000
LIMITS = np.array([4500, 7500], dtype=int)
TARGETS = np.array([.30, .35, .40])
PITCH_LIMIT = .005
COHORT = study.OUTPUT / "thin_camber"
CHECKPOINTS = (
    "092f8d66d55f6bdb0d688274cddcfe6db6de4493dc54720059939c6fc64a8941",
    "f564db33a58eb1e0a6fe3bfdfdf57fbcc771438c9d14401134c88c51a2d58e48",
    "c82bbbbd31e22641f41ecb829b377def4ba7301432f5ba3fd61007f3e8cfacf2",
    "dc96ce621ca5f796ca7b7996f2504d58a85eb902d20062e91256862dd89aeed9",
    "3d3d6d25f2766af597f0e2294b3143a1de1ade915533ccbb8fd84ecb4d85a2e8",
)


@lru_cache(maxsize=1)
def models():
    trained = read(SUMMARY / f"{FAMILY}.json")
    archive = digest(COHORT / "dataset.npz"), digest(COHORT / "manifest.json")
    result = []
    for fold, expected in enumerate(CHECKPOINTS, 1):
        path = OUTPUT / FAMILY / f"fold-{fold}/model.pt"
        if digest(path) != expected:
            raise ValueError(f"GS-ED fold {fold} changed after the selected fivefold run")
        state = torch.load(path, map_location="cpu", weights_only=True)
        meta = state["normalization"]
        if ((meta["dataset_sha256"], meta["dataset_manifest_sha256"]) != archive
                or meta["condition_names"] != ["mach", "alpha_deg", "reynolds"]
                or meta["output_names"] != ["cl", "cdiw", "cmy"]):
            raise ValueError(f"GS-ED fold {fold} does not match the native geometry and response labels")
        model = GaussianSurrogate(3, 3).eval()
        model.load_state_dict(state["gs_ed"])
        conditions, _, physical = normalizers(meta, torch.device("cpu"))
        result.append((model, conditions, physical, state["risk_scale"], expected))
    if trained["dataset_sha256"] != archive[0] or trained["paired_archive"]["gs_ed_risk_cma30"]["paired"] < 1:
        raise ValueError("The selected search lacks its native fivefold evidence")
    return result


def predicted_at_lift(raw, angle):
    lift = raw[:, 0]
    if (not np.isfinite(raw).all() or np.any(raw[:, 1] <= 0) or np.any(np.diff(lift) <= 0)
            or lift[0] > TARGETS[0] or lift[-1] < TARGETS[-1]):
        return None
    drag = np.interp(TARGETS, lift, raw[:, 1])
    pitch = np.interp(TARGETS, lift, raw[:, 2])
    return drag, pitch


@torch.inference_mode()
def score(options, base, reference, drag_reference, pitch_reference):
    angle = np.arange(4, dtype=float)
    c = np.column_stack((np.full(4, reference["MachStart"]), angle, np.full(4, reference["ReCref"])))
    profiles = resample(np.stack([study.perturb(base, *(key / QUANTA), study.THIN) for key in options]), study.X)
    shapes = torch.as_tensor(profiles).repeat_interleave(len(angle), dim=0)
    details = [[] for _ in options]
    for model, condition, physical, calibration, _ in models():
        y = model.draws(shapes, condition(c).repeat(len(options), 1))
        mean = y.mean(dim=1, keepdim=True)
        raw = physical(mean + (y - mean) * calibration).reshape(len(options), len(angle), -1, 3)
        for collection, candidate in zip(details, raw, strict=True):
            if collection and collection[0] is None:
                continue
            matched = [x for draw in candidate.transpose(1, 0, 2) if (x := predicted_at_lift(draw, angle)) is not None]
            if len(matched) >= 12:
                collection.extend(matched)
            else:
                collection.clear()
                collection.append(None)
    output = []
    for draws in details:
        if len(draws) < 60 or draws[0] is None:
            output.append(None)
            continue
        drag, pitch = np.asarray(draws).transpose(1, 0, 2)
        ratios = drag / drag_reference
        pitch_upper = float(np.quantile(np.max(np.abs(pitch) - np.abs(pitch_reference), axis=1), .90))
        # Penalize adverse draws above the target while rewarding further drag reduction.
        risk = float(np.mean(np.maximum(ratios - .98, 0.) ** 2))
        output.append({"risk": risk, "pitch_upper": pitch_upper, "mean_drag_ratio": float(ratios.mean()),
                       "matched_draws": len(draws)})
    return output


def search(base, ref, center, drag_ref, pitch_ref, seen, seed):
    import cma

    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    evolution = cma.CMAEvolutionStrategy(np.clip(center / LIMITS, -.95, .95), .2,
                                         {"popsize": 6, "bounds": [-1., 1.], "verbose": -9,
                                          "seed": np.nan, "randn": lambda n, d: rng.standard_normal((n, d))})
    candidates = {}
    for _ in range(5):
        vectors = evolution.ask()
        controls = np.rint(np.asarray(vectors) * LIMITS).astype(int)
        scores = score(controls, base, ref, drag_ref, pitch_ref)
        losses = []
        for vector, result in zip(controls, scores, strict=True):
            if result is None:
                losses.append(100.)
                continue
            key = tuple(map(int, vector))
            excess = max(result["pitch_upper"] - PITCH_LIMIT, 0.)
            loss = result["risk"] + .01 * result["mean_drag_ratio"] + (1. + excess if excess > 0 else 0.)
            losses.append(loss)
            if key not in seen and key != (0, 0):
                candidates[key] = (loss, result)
        evolution.tell(vectors, losses)
    return [(key, detail) for key, (_, detail) in sorted(candidates.items(), key=lambda row: (row[1][0], row[0]))]


def check_contract(connection, live, benchmark_sha):
    from .airfoil_continuous import STATE

    bound = live["matched_training_baseline"]
    contract = read_state(STATE / "contract.json")
    manifest = read(COHORT / "manifest.json")
    prior = read(study.WORK / "airfoil_tandem/vspaero_optimum/native/summary.json")
    (registered,) = connection.execute("SELECT value FROM metadata WHERE name='contract'").fetchone()
    if (bound["native_contract"]["benchmark_sha256"] != benchmark_sha or bound["candidate_id"] != "section-11"
            or json.loads(registered) != contract or contract["lineage"] != prior["lineage"]
            or contract["lineage"]["model_sha256"] != manifest["model_sha256"]
            or any(contract[k] != manifest[k] for k in ("mesh", "wake_nodes", "wake_iterations", "wake_relaxation"))
            or contract["pitch_preference"] != PITCH_LIMIT
            or manifest["alpha_deg"] != [0., 1., 2., 3.] or not np.array_equal(contract["lift_targets"], TARGETS)):
        raise ValueError("GS-ED is outside the frozen native two-control solver contract")
    drag = np.asarray([p["cdiw"] for p in bound["points"]])
    pitch = np.asarray([p["cmy"] for p in prior["baseline"]["matched_points"]])
    return drag, pitch


def current():
    from .airfoil_continuous import STATE

    status = read_state(STATE / "status.json") or {}
    updated = datetime.fromisoformat(status["updated_utc"])
    if status.get("phase") != "searching" or (STATE / "STOP").is_file():
        return None
    return status if 0 <= (datetime.now(timezone.utc) - updated).total_seconds() <= 90 else None


def room(connection, status):
    active = set(status.get("active", ()))
    queued = list(connection.execute("SELECT id,generation,source FROM trials WHERE state='queued'"))
    waiting = [(id, generation) for id, generation, _ in queued
               if id not in active]
    waiting_count = len(waiting)
    if waiting_count < 1 or any(source == SOURCE for _, _, source in queued):
        return 0, None
    return 1, waiting[0][1]


def feed(benchmark_sha, *, dry_run):
    from .a71_pitch_search import connect, verified_goal
    from .airfoil_continuous import STATE

    view = current()
    common = {"method": SOURCE, "surrogate_candidates": 30, "extra_solver_slots": 0}
    if view is None:
        return {**common, "phase": "waiting_for_live_worker"}
    file = STATE / "search.sqlite3"
    with closing(connect(file)) as db:
        drag, pitch = check_contract(db, view, benchmark_sha)
        allowance, generation = room(db, view)
        if not dry_run and not allowance:
            return {**common, "phase": "waiting_for_queue_window"}
        row = db.execute("SELECT fore,aft FROM trials WHERE state='matched' AND abs(fore)<=? AND abs(aft)<=?"
                         " AND pitch<=? ORDER BY score,id LIMIT 1", (*map(int, LIMITS), PITCH_LIMIT)).fetchone()
        seen = set(db.execute("SELECT fore,aft FROM trials"))
    base = study.section(study.curves(study.wing_node(study.MODEL)[0])[study.STATION], study.X)
    seed = generation if generation is not None else len(seen)
    options = search(base, study.references(), np.asarray(row if row is not None else (0, 0)), drag, pitch, seen, seed)
    report = {**common, "worker_pid": view["pid"], "model_sha256": [item[-1] for item in models()]}
    if dry_run:
        return {**report, "phase": "proposal_preview", "proposals": [{"controls": list(pair), **detail}
                                                                       for pair, detail in options[:3]]}
    if verified_goal(benchmark_sha):
        return {**report, "phase": "verified_goal_met"}
    inserted = []
    with closing(connect(file, writable=True)) as db:
        db.execute("BEGIN IMMEDIATE")
        with db:
            latest = current()
            if latest is None:
                return {**report, "phase": "waiting_for_live_worker"}
            check_contract(db, latest, benchmark_sha)
            allowance, generation = room(db, latest)
            for (fore, aft), detail in options[:allowance]:
                identifier = "wing-" + identity([fore, aft])[:14]
                write = db.execute("INSERT OR IGNORE INTO trials(fore,aft,id,generation,source,state) VALUES (?,?,?,?,?,'queued')",
                                   (fore, aft, identifier, generation, SOURCE))
                if write.rowcount:
                    inserted.append({"id": identifier, "reason": SOURCE, "offsets": [fore / QUANTA, aft / QUANTA], **detail})
    return {**report, "phase": "pending_native_solver" if inserted else "waiting_for_queue_window", "inserted": inserted}
