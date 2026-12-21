"""Run the checkpointed A-71 spanwise search against matched native drag."""

import argparse
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time

import numpy as np

from ps.core import ROOT, digest, identity, read, save, utc
from . import vspaero_airfoil_study as study
from .wing_search_native import evaluate_candidate, native_contract
from .wing_search_policy import load_policy
from .wing_search_reference import (NATIVE_FIELDS, build_reference, compare_candidate,
                                    matched_training_baseline, training_drag_comparison)
from .wing_search_resources import BudgetStopped, use_normal_windows_priority
from .wing_search_services import QWEN_PERIOD, SearchServices


WORK = ROOT.parents[1] / "work" / "airfoil_tandem"
STATE = WORK / "wing_3d" / "continuous"
TRAINING = WORK / "wing_3d" / "a71_spanwise_combined.npz"
MODEL = WORK / "wing_3d" / "native-spanwise-superwing-transfer"
BRIDGE = WORK / "wing_tandem_bridge"
FRESH = BRIDGE / "fresh_spanwise_01" / "a71_fresh_spanwise.npz"
BOUNDS = np.array([.0015, .0015, .0075, .01125, .0015, .0015])
QUANTA = 1_000_000
WINDOW = 12
AUDIT_SECONDS = 600
PLATEAU_RATIO = .0001
MINIMUM_FREE = 2 * 1024**3


def safe_save(path, payload):
    for attempt in range(7):
        try:
            save(path, payload)
            return
        except PermissionError:
            if attempt == 6:
                raise
            time.sleep(.10 * (attempt + 1))


def quantize(offsets):
    points = np.asarray(offsets, dtype=np.float64)
    if points.shape != (6,) or not np.isfinite(points).all():
        raise ValueError("A candidate requires six finite spanwise camber controls")
    inside = np.clip(points, -BOUNDS, BOUNDS)
    return tuple(int(value) for value in np.rint(inside * QUANTA))


def decoded(key):
    return [float(value) / QUANTA for value in key]


def connect(path):
    database = sqlite3.connect(path, timeout=30)
    database.row_factory = sqlite3.Row
    database.executescript("""
        PRAGMA journal_mode = WAL;
        CREATE TABLE IF NOT EXISTS queue (
            ordinal INTEGER PRIMARY KEY,
            candidate_key TEXT NOT NULL UNIQUE,
            offsets TEXT NOT NULL,
            origin TEXT NOT NULL,
            state TEXT NOT NULL DEFAULT 'pending',
            attempts INTEGER NOT NULL DEFAULT 0,
            result TEXT,
            comparison TEXT,
            max_ratio REAL,
            mean_ratio REAL,
            error TEXT,
            updated_utc TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS audits (
            ordinal INTEGER PRIMARY KEY,
            finished_count INTEGER NOT NULL,
            regime INTEGER NOT NULL,
            recorded_utc TEXT NOT NULL,
            audit TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS confirmations (
            candidate_key TEXT PRIMARY KEY,
            result TEXT NOT NULL,
            recorded_utc TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS comparative_scores ON queue(max_ratio, mean_ratio);
    """)
    return database


def scored(database):
    rows = database.execute(
        "SELECT * FROM queue WHERE max_ratio IS NOT NULL ORDER BY ordinal DESC LIMIT 256"
    ).fetchall()
    return [(row, json.loads(row["comparison"])) for row in reversed(rows)]


def best_match(database):
    row = database.execute(
        "SELECT * FROM queue WHERE max_ratio IS NOT NULL ORDER BY max_ratio, mean_ratio LIMIT 1"
    ).fetchone()
    return (row, json.loads(row["comparison"])) if row else None


def plateau(database, completed_count, last_checked):
    """Use only solver-scored designs and remember the last diagnostic window."""
    if completed_count - last_checked < WINDOW:
        return False, None
    cutoff = database.execute(
        "SELECT ordinal FROM queue WHERE state IN ('matched','rejected','failed') "
        "ORDER BY ordinal DESC LIMIT 1 OFFSET ?", (WINDOW - 1,),
    ).fetchone()[0]
    count, current = database.execute(
        "SELECT count(max_ratio), min(max_ratio) FROM queue WHERE ordinal>=?", (cutoff,),
    ).fetchone()
    if count < WINDOW // 2:
        return True, "sparse_native_evidence"
    previous, = database.execute(
        "SELECT min(max_ratio) FROM queue WHERE ordinal<?", (cutoff,),
    ).fetchone()
    previous = previous if previous is not None else 1.
    return (True, "matched_drag_improvement_stalled") if previous - current < PLATEAU_RATIO else (False, None)


def reference_anchor(reference):
    seeds = reference.get("seed_offsets", [])
    if not seeds:
        raise ValueError("Reference has no installable six-control comparator")
    return np.asarray(seeds[0], dtype=np.float64)


def bind_reference(database, directory):
    checksum = digest(directory / "reference.json")
    pin = database.execute("SELECT value FROM settings WHERE key='reference_sha256'").fetchone()
    if pin and pin[0] != checksum:
        raise RuntimeError("The frozen comparison archive differs from the search checkpoint")
    if not pin:
        with database:
            database.execute("INSERT INTO settings VALUES('reference_sha256', ?)", (checksum,))


def latest_audit(database):
    return database.execute("SELECT * FROM audits ORDER BY ordinal DESC LIMIT 1").fetchone()


def status(directory, database, reference, phase, active=None, services=None, *, drag_stage=False):
    best = best_match(database)
    training_baseline = matched_training_baseline(reference)
    audit = latest_audit(database)
    counts = {row[0]: row[1] for row in database.execute("SELECT state,count(*) FROM queue GROUP BY state")}
    confirmations = [
        {"candidate_key": row["candidate_key"], "result": json.loads(row["result"])}
        for row in database.execute("SELECT * FROM confirmations ORDER BY recorded_utc DESC LIMIT 3")
    ]
    payload = {
        "updated_utc": utc(),
        "pid": os.getpid(),
        "phase": phase,
        "active_trial": active,
        "solver_process_limit": 1,
        "trials": counts,
        "matched_comparisons": counts.get("matched", 0),
        "reference_sha256": digest(directory / "reference.json"),
        "native_envelope": reference["envelope"],
        "training_envelope": reference["training_envelope"],
        "matched_training_baseline": training_baseline,
        "best_vs_training_baseline": (training_drag_comparison(best[1]["points"], training_baseline)
                                      if best else None),
        "best": (
            {"candidate_key": best[0]["candidate_key"], "origin": best[0]["origin"],
             "offsets": json.loads(best[0]["offsets"]), "comparison": best[1],
             "receipt": json.loads(best[0]["result"]).get("result_path")} if best else None
        ),
        "latest_diagnostic": json.loads(audit["audit"]) if audit else None,
        "fine_mesh_research": confirmations,
        "aircraft_gate": reference.get("aircraft_gate"),
        "external_reference_status": reference.get("literature"),
        "all_training_cohorts_beaten": False,
    }
    if drag_stage:
        from .auxiliary_drag_policy import AUXILIARY_SOURCE
        payload.update(sampling_strategy=AUXILIARY_SOURCE, pitching_moment_stage="deferred")
    if services is not None:
        payload.update(services.snapshot())
        payload["solver_process_limit"] = payload["resources"]["slot_limits"]["total"]
    safe_save(directory / "status.json", payload)


def native_pool(center, ordinal, regime, items):
    rng = np.random.default_rng(21871 + 7919 * ordinal)
    scales = (.00018, .00036, .00072, .0014, .00009)
    radius = scales[regime % len(scales)]
    axes = np.vstack((np.eye(6), -np.eye(6)))
    directions = axes[np.roll(np.arange(12), -(ordinal % 12))]
    local = center + directions * radius
    cohort = np.vstack((local, center + rng.uniform(-radius, radius, (48, 6))))
    # Reuse the trend in verified native comparisons. It can order trials,
    # while every rank improvement still requires a matched solver receipt.
    if len(items) >= 9 and ordinal % 5 != 0:
        x = np.array([json.loads(row["offsets"]) for row, _ in items]) / BOUNDS
        y = np.array([value["max_ratio"] for _, value in items])
        features = np.column_stack((np.ones(len(x)), x, x*x))
        regularizer = np.diag([0., *([.015] * (features.shape[1] - 1))])
        weights = np.linalg.solve(features.T @ features + regularizer, features.T @ y)
        trial = np.clip(cohort / BOUNDS, -1., 1.)
        estimates = np.column_stack((np.ones(len(trial)), trial, trial*trial)) @ weights
        cohort = cohort[np.argsort(estimates)]
    for vector in cohort:
        yield vector, "native_local_probe"
    for vector in rng.uniform(-BOUNDS, BOUNDS, (128, 6)):
        yield vector, "native_space_exploration"


def last_audit_age(row):
    if row is None:
        return float("inf")
    return (datetime.now(timezone.utc) - datetime.fromisoformat(row["recorded_utc"])).total_seconds()


def record_audit(directory, database, assistant, history, compatibility, min_age, manual):
    last = latest_audit(database)
    before = last["finished_count"] if last else 0
    previous_audit = json.loads(last["audit"]) if last else {}
    last_plateau_window = previous_audit.get("last_plateau_window", 0)
    plateau_window_due = history - last_plateau_window >= WINDOW
    stalled, reason = plateau(database, history, last_plateau_window)
    last_regime = last["regime"] if last else 0
    if last and not manual and not plateau_window_due and (history - before < WINDOW and last_audit_age(last) < min_age):
        return last_regime, previous_audit.get("guidance_usable", False)
    snapshot = [
        json.loads(row[0]) for row in reversed(database.execute(
            "SELECT result FROM queue WHERE result IS NOT NULL ORDER BY ordinal DESC LIMIT 32"
        ).fetchall())
    ]
    experience = {
        "recorded_utc": utc(), "finished_count": history,
        "trigger": reason if stalled else ("startup" if last is None else "periodic"),
        "plateau": stalled,
        "last_plateau_window": history if plateau_window_due else last_plateau_window,
        "compatibility": compatibility,
    }
    good = False
    if assistant is not None:
        try:
            diagnostics = assistant.diagnose(snapshot)
            experience["tandem"] = diagnostics
            probe = diagnostics["heldout_frozen_gradient_probe"]
            ranking = diagnostics["drag_ranking_at_measured_alpha"]
            good = probe["pass"] and (
                ranking is None or ranking["compared_pairs"] < 8 or ranking["direction_agreement"] >= .55
            )
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            experience["tandem"] = {"error_type": type(error).__name__, "detail": str(error)}
    experience["guidance_usable"] = good
    regime = last_regime + int(stalled)
    experience["search_response"] = (
        "change trust radius and favor exact native probes" if stalled
        else "retain current search radius"
    )
    experience["regime"] = regime
    with database:
        database.execute(
            "INSERT INTO audits(finished_count,regime,recorded_utc,audit) VALUES(?,?,?,?)",
            (history, regime, experience["recorded_utc"], json.dumps(experience, allow_nan=False)),
        )
    safe_save(directory / "plateau-latest.json", experience)
    print(f"{experience['recorded_utc']} diagnostic={experience['trigger']} guidance={good}", flush=True)
    return regime, good


def tandem_candidates(reference, assistant, center):
    if assistant is None:
        return []
    try:
        flight = reference["native_contract"]["reference"]
        for anchor in [center, *reference.get("seed_offsets", [])[:6]]:
            if not assistant.support(anchor)[0][0]:
                continue
            bracketed, values = assistant.matched_predictions([anchor])
            if not bracketed[0]:
                continue
            conditions = [[flight["MachStart"], alpha, flight["ReCref"]] for alpha, _, _, _ in values[0]]
            targets = [[point["target_cl"], cd * .998, cmy]
                       for point, (_, _, cd, cmy) in zip(reference["envelope"], values[0], strict=True)]
            valid = [
                proposal
                for proposal in assistant.propose(conditions, targets, limit=6, anchor_offsets=anchor)
                if len(proposal.get("predicted_matched_points") or []) == len(reference["envelope"])
            ]
            if valid:
                return valid
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print(f"{utc()} tandem guidance moved to native proposals: {error}", flush=True)
    return []


def auxiliary_vectors(database, reference, ordinal):
    from .auxiliary_drag import sample_drag
    from .auxiliary_drag_policy import AUXILIARY_SOURCE, trained_prior

    base = "SELECT candidate_key, offsets, max_ratio FROM queue WHERE state='matched' AND max_ratio>0"
    first = database.execute(base + " ORDER BY max_ratio, mean_ratio, ordinal LIMIT 80")
    latest = database.execute(base + " ORDER BY ordinal DESC LIMIT 112")
    measured = {row["candidate_key"]: row for group in (first, latest) for row in group}
    observations = list(measured.values())
    x = np.asarray([json.loads(row["offsets"]) for row in observations], dtype=float).reshape(-1, len(BOUNDS)) / BOUNDS
    y = np.asarray([row["max_ratio"] for row in observations], dtype=float)
    candidates = database.execute("SELECT offsets FROM queue")
    seen = np.asarray([json.loads(row[0]) for row in candidates], dtype=float).reshape(-1, len(BOUNDS)) / BOUNDS
    anchor = x[np.argmin(y)] if y.size else reference_anchor(reference) / BOUNDS
    # This lane dispatches one design at a time. Retain the sampler's periodic global slot.
    batch_size = 5 if ordinal % 5 == 4 else 1
    chosen = sample_drag(x, y, seen=seen, count=batch_size, seed=21871 + 7919 * ordinal,
                         quantum=1. / (QUANTA * BOUNDS), anchor=anchor, prior=trained_prior("wing"))
    return [(chosen[-1] * BOUNDS, AUXILIARY_SOURCE)] if len(chosen) else []


def select_trial(database, reference, assistant, regime, use_guidance, items, advisory=None, *, drag_stage=False):
    state_query = "SELECT * FROM queue WHERE state IN ('pending','running','retry')"
    parameters = ()
    if drag_stage:
        from .auxiliary_drag_policy import AUXILIARY_SOURCE
        state_query += " AND origin=?"
        parameters = (AUXILIARY_SOURCE,)
    prior = database.execute(state_query + " ORDER BY ordinal LIMIT 1", parameters).fetchone()
    if prior is not None:
        return prior
    ordinal = database.execute("SELECT count(*) FROM queue").fetchone()[0]
    if drag_stage:
        vectors = auxiliary_vectors(database, reference, ordinal)
    elif ordinal == 0:
        vectors = [(reference_anchor(reference), "frozen_incumbent_recheck")]
    else:
        best = best_match(database)
        center = np.asarray(json.loads(best[0]["offsets"])) if best else reference_anchor(reference)
        vectors = []
        if use_guidance and ordinal % 4 == 2:
            vectors.extend((row["offsets"], "tandem_projection")
                           for row in tandem_candidates(reference, assistant, center))
        vectors.extend(native_pool(center, ordinal, regime, items))
        if advisory is not None:
            option, _ = advisory
            advisor = option.get("advisor_kind", "qwen")
            vectors.insert(0, (option["offsets"], f"{advisor}_advised_{option['source']}"))
    for vector, origin in vectors:
        key = quantize(vector)
        text_key = ",".join(map(str, key))
        if database.execute("SELECT 1 FROM queue WHERE candidate_key=?", (text_key,)).fetchone():
            continue
        with database:
            cursor = database.execute(
                "INSERT INTO queue(candidate_key,offsets,origin,updated_utc) VALUES(?,?,?,?)",
                (text_key, json.dumps(decoded(key)), origin, utc()),
            )
        return database.execute("SELECT * FROM queue WHERE ordinal=?", (cursor.lastrowid,)).fetchone()
    raise RuntimeError("No unevaluated quantized proposal was generated")


def run_trial(directory, database, row, reference, contract, services=None, *, drag_stage=False):
    offsets = json.loads(row["offsets"])
    with database:
        database.execute(
            "UPDATE queue SET state='running',attempts=attempts+1,updated_utc=? WHERE ordinal=?",
            (utc(), row["ordinal"]),
        )
    status(directory, database, reference, "native_solver_active", {
        "ordinal": row["ordinal"], "offsets": offsets, "origin": row["origin"],
    }, services, drag_stage=drag_stage)
    try:
        result = evaluate_candidate(directory / "native", offsets, expected_contract_id=contract["id"])
        evaluation = compare_candidate(reference, result)
        state = "matched" if evaluation["max_ratio"] is not None else "rejected"
        with database:
            database.execute(
                "UPDATE queue SET state=?,result=?,comparison=?,max_ratio=?,mean_ratio=?,error=NULL,updated_utc=? "
                "WHERE ordinal=?",
                (state, json.dumps(result, allow_nan=False), json.dumps(evaluation, allow_nan=False),
                 evaluation["max_ratio"], evaluation["mean_ratio"], utc(), row["ordinal"]),
            )
        print(f"{utc()} trial={row['ordinal']} {state} max_ratio={evaluation['max_ratio']}", flush=True)
        return state
    except (OSError, RuntimeError, ValueError, KeyError, TimeoutError) as error:
        state = "retry" if row["attempts"] < 2 else "failed"
        with database:
            database.execute(
                "UPDATE queue SET state=?,error=?,updated_utc=? WHERE ordinal=?",
                (state, f"{type(error).__name__}: {error}", utc(), row["ordinal"]),
            )
        print(f"{utc()} trial={row['ordinal']} {state}: {error}", flush=True)
        return state


def review_candidates(database, reference, items, completed, regime, services, assistant):
    if completed < 2 or services.advice_last_round == completed // QWEN_PERIOD or services.qwen:
        return
    best = best_match(database)
    if not best:
        return
    center = np.asarray(json.loads(best[0]["offsets"]))
    predicted = tandem_candidates(reference, assistant, center)[:3]
    options = []
    seen = set()
    alternatives = [
        (row["offsets"], "tandem_projection", row.get("predicted_matched_drag_ratio_vs_anchor"))
        for row in predicted
    ]
    alternatives.extend((vector, origin, None) for vector, origin in native_pool(center, completed + 5, regime, items))
    for vector, origin, estimate in alternatives:
        key = quantize(vector)
        text_key = ",".join(map(str, key))
        if key in seen or database.execute("SELECT 1 FROM queue WHERE candidate_key=?", (text_key,)).fetchone():
            continue
        seen.add(key)
        options.append({"id": f"wing-option-{len(options)+1}", "source": origin, "offsets": decoded(key),
                        "predicted_matched_drag_ratio_vs_anchor": estimate})
        if len(options) == 8:
            break
    score = best[1]
    information = {
        "completed_matched": len(items), "regime": regime, "best_worst_drag_ratio": score["max_ratio"],
        "best_mean_drag_ratio": score["mean_ratio"], "best_pitch_preference_met": score.get("pitch_preference_met"),
        "goal": "Lower induced drag at all three matched lift points through measured native VSPAERO.",
    }
    try:
        history = [json.loads(row["offsets"]) for row, _ in items] if services.needs_history() else ()
        services.submit_advice(completed // QWEN_PERIOD, information, options, BOUNDS, anchor=center, history=history)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"{utc()} local wing adviser deferred, native search continues: {error}", flush=True)


def confirm_frontier(database, services):
    complete = services.collect_fine()
    if complete:
        key, _, result = complete
        previous = database.execute(
            "SELECT result FROM confirmations WHERE candidate_key=?", (key,),
        ).fetchone()
        earlier = json.loads(previous[0]) if previous else {}
        result = {"runtime": "parallel_independent_angle_v1", **result}
        if result.get("status") == "solver_or_io_retryable":
            result["attempts"] = earlier.get("attempts", 0) + 1
        if earlier and earlier.get("runtime") != result["runtime"]:
            result["previous_confirmation"] = earlier
        with database:
            database.execute("INSERT OR REPLACE INTO confirmations VALUES(?,?,?)",
                             (key, json.dumps(result, allow_nan=False), utc()))
    winner = best_match(database)
    if not winner or services.fine:
        return
    row, evidence = winner
    previous = database.execute(
        "SELECT * FROM confirmations WHERE candidate_key=?", (row["candidate_key"],),
    ).fetchone()
    prior_result = json.loads(previous["result"]) if previous else {}
    if not evidence["screen_pass"]:
        return
    if previous:
        if prior_result.get("runtime") == "parallel_independent_angle_v1" and (
            prior_result.get("status") != "solver_or_io_retryable"
            or prior_result.get("attempts", 1) >= 3 or last_audit_age(previous) < 600
        ):
            return
        if prior_result.get("mesh_check_pass"):
            return
    if services.submit_fine(row["candidate_key"], row["ordinal"], json.loads(row["offsets"])):
        print(f"{utc()} fine verification dispatched for trial {row['ordinal']} beside coarse search", flush=True)


def configure_reference(directory, contract):
    filename = directory / "reference.json"
    if filename.exists():
        reference = read(filename)
    else:
        reference = build_reference(
            [BRIDGE / "a71_matched_lift.npz", FRESH],
            operational_status=WORK / "continuous" / "status.json",
        )
        if any(reference["native_contract"][key] != contract[key] for key in NATIVE_FIELDS):
            raise RuntimeError("Reference evidence and installed native solver are incompatible")
        reference["runtime_contract_id"] = contract["id"]
        safe_save(filename, reference)
    if reference["runtime_contract_id"] != contract["id"]:
        raise RuntimeError("Runtime native solver contract differs from the frozen reference")
    return reference


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, default=STATE)
    parser.add_argument("--model-dir", type=Path, default=MODEL)
    advisory_options = parser.add_mutually_exclusive_group()
    advisory_options.add_argument("--advisor-policy", type=Path, help="Apply a fixed synthetic advisor receipt offline.")
    advisory_options.add_argument("--ultra-advisor", action="store_true",
                                  help="Periodically request a search rule using synthetic-only hosted Ultra exercises.")
    parser.add_argument("--limit", type=int, help="Optional smoke-run limit on completed attempts this invocation.")
    parser.add_argument("--audit-now", action="store_true")
    parser.add_argument("--normal-priority", action="store_true", help="Use ordinary Windows scheduling for this lane")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        advisor_policy = load_policy(args.advisor_policy) if args.advisor_policy is not None else None
    except (OSError, ValueError) as error:
        parser.error(f"--advisor-policy: {error}")
    if args.normal_priority and os.name == "nt":
        use_normal_windows_priority()
    from .auxiliary_drag_policy import drag_stage_active
    drag_stage = drag_stage_active()
    directory = args.state_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (study.lock(replace(study.THIN, directory=directory)),
          closing(connect(directory / "search.sqlite3")) as database,
          SearchServices(directory, advisor_policy=None if drag_stage else advisor_policy,
                         ultra_advisor=args.ultra_advisor and not drag_stage) as services):
        contract = native_contract()
        if not np.array_equal(BOUNDS, contract["offset_max_abs_over_chord"]):
            raise RuntimeError("Search bounds differ from the verified native installation limits")
        reference = configure_reference(directory, contract)
        bind_reference(database, directory)
        assistant = None
        compatibility = {"status": "deferred_during_auxiliary_drag"}
        if not drag_stage:
            try:
                import torch
                from .wing_search_tandem import WingSearchTandem
                torch.set_num_threads(2)
                assistant = WingSearchTandem(args.model_dir, TRAINING, bounds=BOUNDS)
                supported, distance = assistant.support(reference_anchor(reference))
                compatibility = {"status": "initialized", "model": str(args.model_dir.resolve()),
                                 "operational_incumbent_in_model_domain": bool(supported[0]),
                                 "operational_incumbent_latent_distance": float(distance[0])}
            except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
                compatibility = {"status": "native_fallback", "detail": str(error)}
                assistant = None
        attempted = 0
        inspect_now = args.audit_now
        stop = directory / "STOP"
        while not stop.exists():
            if shutil.disk_usage(directory).free < MINIMUM_FREE:
                status(directory, database, reference, "waiting_for_disk", services=services, drag_stage=drag_stage)
                time.sleep(20)
                continue
            if drag_stage:
                advisory = None
                row = select_trial(database, reference, None, 0, False, (), drag_stage=True)
            else:
                services.refresh_advisor()
                items = scored(database)
                completed, = database.execute(
                    "SELECT count(*) FROM queue WHERE state IN ('matched','rejected','failed')"
                ).fetchone()
                regime, guidance = record_audit(
                    directory, database, assistant, completed, compatibility, AUDIT_SECONDS, inspect_now,
                )
                inspect_now = False
                confirm_frontier(database, services)
                review_candidates(database, reference, items, completed, regime, services, assistant if guidance else None)
                advisory = services.advise()
                row = select_trial(database, reference, assistant, regime, guidance, items, advisory)
            if advisory and row["origin"].startswith(("qwen_advised_", "fixed_policy_advised_", "ultra_policy_advised_")):
                print(f"{utc()} trial={row['ordinal']} prioritized by {advisory[1]}", flush=True)
            try:
                with services.budget.reserve("coarse", stop_requested=services.stopped):
                    state = run_trial(directory, database, row, reference, contract, services, drag_stage=drag_stage)
            except BudgetStopped:
                break
            attempted += 1
            if args.limit is not None and attempted >= args.limit:
                break
            if state in {"retry", "failed"}:
                time.sleep(10)
        status(directory, database, reference, "paused" if stop.exists() else "smoke_complete",
               services=services, drag_stage=drag_stage)


if __name__ == "__main__":
    main()

