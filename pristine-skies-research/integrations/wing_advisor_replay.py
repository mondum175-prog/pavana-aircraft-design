"""Compare fixed adviser policies on a local, recorded VSPAERO search."""

import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

from ps.core import digest, read, save, utc
from .wing_search_policy import rank_options
from .wing_search_qwen import BOUNDS, review_milestone
from .wing_search_reference import AIRCRAFT_BENCHMARK
from .wing_advisor_synthetic_policy import HOSTED_MODEL, LOCAL_MODEL, PROMPT_SHA256, STRATEGIES


def load_policy(path, model):
    policy = read(path)
    if (set(policy) != {"schema", "model_tag", "strategy", "synthetic_prompt_sha256"}
            or policy["schema"] != "pavana-fixed-wing-advisor-v1" or policy["model_tag"] != model
            or policy["strategy"] not in STRATEGIES or policy["synthetic_prompt_sha256"] != PROMPT_SHA256):
        raise ValueError(f"Policy is not from the matched synthetic prompt: {path}")
    return policy


def read_archive(state):
    reference_path = state / "reference.json"
    reference = read(reference_path)
    contract = reference["native_contract"]
    if contract["benchmark_sha256"] != digest(AIRCRAFT_BENCHMARK):
        raise ValueError("Archived and current aircraft benchmark hashes differ")
    uri = (state / "search.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=20)) as database:
        database.row_factory = sqlite3.Row
        database.execute("BEGIN")
        pinned = database.execute("SELECT value FROM settings WHERE key='reference_sha256'").fetchone()
        if not pinned or pinned[0] != digest(reference_path):
            raise ValueError("Search reference disagrees with its frozen receipt")
        rows = [dict(row) for row in database.execute(
            "SELECT ordinal, offsets, result, comparison, state FROM queue "
            "WHERE state IN ('matched','rejected','failed') ORDER BY ordinal"
        )]
    return reference, rows


def saved_cost(state, result):
    folder = Path(result["result_path"]).resolve().parent
    if not folder.is_relative_to((state / "native").resolve()):
        raise ValueError("Unexpected native results location")
    receipts = [attempt / "result.json" for attempt in sorted(folder.glob("alpha-*/attempt-*"))
                if attempt.is_dir()]
    if len(receipts) < result["native_invocations"] or not receipts or not all(path.is_file() for path in receipts):
        raise ValueError("Incomplete timed native attempt history")
    seconds = [read(p)["runtime_s"] for p in receipts]
    if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in seconds):
        raise ValueError("Invalid native time receipt")
    return math.fsum(seconds)


def features(offsets):
    data = np.asarray(offsets, dtype=float) / BOUNDS
    return np.column_stack((np.ones(len(data)), data, data * data))


def development_context(rows, contract, first_test):
    history = []
    for row in rows:
        if row["ordinal"] >= first_test or not row["result"] or not row["comparison"]:
            continue
        if json.loads(row["result"])["native_contract"]["id"] != contract:
            continue
        outcome = json.loads(row["comparison"])
        if outcome["max_ratio"] is not None:
            history.append((json.loads(row["offsets"]), outcome["max_ratio"]))
    if len(history) < 32:
        raise ValueError("The chronological development split is too small")
    anchors, labels = zip(*history, strict=True)
    x = features(anchors)
    regularizer = np.diag([0.0, *([0.015] * (x.shape[1] - 1))])
    weights = np.linalg.solve(x.T @ x + regularizer, x.T @ np.asarray(labels))
    best = int(np.argmin(labels))
    return anchors, anchors[best], labels[best], weights


def evaluate_pools(state, rows, contract, first_test, last_test, boards):
    holdout = [row for row in rows if first_test <= row["ordinal"] <= last_test]
    size = 8
    groups = [holdout[i:i + size] for i in range(0, len(holdout) - size + 1, size)]
    # Spread the fixed evaluation budget across the chronologically held-out interval.
    indices = np.linspace(0, len(groups) - 1, min(boards, len(groups)), dtype=int)
    for index in indices:
        group = groups[index]
        try:
            outcomes = {}
            for row in group:
                result = json.loads(row["result"] or "null")
                comparison = json.loads(row["comparison"] or "null")
                if not result or not comparison or result["native_contract"]["id"] != contract:
                    raise ValueError("Missing or unmatched candidate receipt")
                outcomes[row["ordinal"]] = (comparison, saved_cost(state, result))
        except (TypeError, OSError, KeyError, ValueError):
            yield group, None
            continue
        yield group, outcomes


def summarize(records):
    hours = math.fsum(row["seconds"] for row in records) / 3600
    result = {"selected_candidates": len(records), "native_lane_hours": hours}
    for label in ("verified_aircraft_pass", "screen_pass", "screen_and_pitch_preference"):
        passes = sum(row[label] for row in records)
        result[label] = passes
        result[label + "_per_hour"] = passes / hours if hours else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--ultra-policy", type=Path, required=True)
    parser.add_argument("--qwen-policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-test-ordinal", type=int, default=1300)
    parser.add_argument("--last-test-ordinal", type=int, default=1699)
    parser.add_argument("--boards", type=int, default=50)
    parser.add_argument("--live-qwen", action="store_true")
    args = parser.parse_args()
    if args.boards < 1 or args.last_test_ordinal < args.first_test_ordinal or args.output.exists():
        parser.error("Use a valid test interval, a positive board count, and a new output path")
    state = args.state.resolve()
    policies = {"ultra-policy": load_policy(args.ultra_policy, HOSTED_MODEL),
                "qwen-policy": load_policy(args.qwen_policy, LOCAL_MODEL)}
    reference, rows = read_archive(state)
    contract = reference["runtime_contract_id"]
    history, anchor, anchor_ratio, weights = development_context(rows, contract, args.first_test_ordinal)
    records = {key: [] for key in policies}
    if args.live_qwen:
        records["local-qwen-review"] = []
    omitted = 0
    qwen_abstentions = 0
    for group, outcomes in evaluate_pools(state, rows, contract, args.first_test_ordinal,
                                           args.last_test_ordinal, args.boards):
        if outcomes is None:
            omitted += 1
            continue
        offsets = [json.loads(row["offsets"]) for row in group]
        options = [
            {"id": f"option-{i + 1}", "source": "native_local_probe", "offsets": vector,
             "predicted_matched_drag_ratio_vs_anchor": float(prediction) / anchor_ratio}
            for i, (vector, prediction) in enumerate(zip(offsets, features(offsets) @ weights, strict=True))
        ]
        choices = {key: rank_options(options, BOUNDS, policy["strategy"], anchor, history)[0]["id"]
                   for key, policy in policies.items()}
        if args.live_qwen:
            receipt = review_milestone({"completed_matched": len(history), "best_worst_drag_ratio": anchor_ratio},
                                       options, receipt_path=args.output.parent / "local-qwen" /
                                       f"board-{group[0]['ordinal']}.json")
            if receipt["status"] != "reviewed":
                qwen_abstentions += 1
                continue
            choices["local-qwen-review"] = receipt["option_id"]
        for lane, option_id in choices.items():
            ordinal = group[int(option_id.rsplit("-", 1)[-1]) - 1]["ordinal"]
            comparison, seconds = outcomes[ordinal]
            records[lane].append({"board": group[0]["ordinal"], "ordinal": ordinal, "seconds": seconds,
                                  "verified_aircraft_pass": comparison["verified_aircraft_pass"] is True,
                                  "screen_pass": comparison["screen_pass"] is True,
                                  "screen_and_pitch_preference": comparison["screen_pass"] is True
                                  and comparison.get("pitch_preference_met") is True})
        if args.live_qwen:
            print(f"{utc()} board {group[0]['ordinal']} compared", flush=True)
    if not records["ultra-policy"]:
        raise ValueError("No fully timed paired boards were scored")
    matched_choices = sum(a["ordinal"] == b["ordinal"] for a, b in
                          zip(records["ultra-policy"], records["qwen-policy"], strict=True))
    report = {"scope": "Retrospective fixed-budget replay on archived isolated-wing proposals; no new native launches",
              "clock": "Summed saved native-run runtime_s, including recorded failed attempts; no model/API time",
              "benchmark_sha256": reference["native_contract"]["benchmark_sha256"],
              "native_contract_id": contract, "development_matched_candidates": len(history),
              "first_test_ordinal": args.first_test_ordinal, "last_test_ordinal": args.last_test_ordinal,
              "archive_end": rows[-1]["ordinal"], "same_ultra_qwen_choices": matched_choices,
              "omitted_boards_missing_or_mismatched_evidence": omitted, "local_qwen_abstentions": qwen_abstentions,
              "policies": policies, "summary": {key: summarize(data) for key, data in records.items()},
              "selections": records}
    save(args.output, report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
