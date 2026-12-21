"""Exercise both local Qwen reviewers on three synthetic, evidence-bounded comparisons."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "qwen_fixtures"
sys.path.insert(0, str(ROOT))


def record(label, drag, *, failed=False, fuel=None):
    mission = json.loads((ROOT / "configs" / "mission.json").read_bytes())
    key = "fixture-" + label
    model_hash = hashlib.sha256(("synthetic geometry " + key).encode()).hexdigest()
    solver_hash = hashlib.sha256(b"synthetic shared VSPAERO build").hexdigest()
    point = {
        "status": "native_failure" if failed else "completed",
        "history_accepted": not failed, "cl": 0.35, "cdiw": drag - 0.02, "cd_total": drag,
        "flight": {"mach": 0.78, "altitude_m": 10668, "density_kg_m3": 0.38,
                   "speed_m_s": 230, "viscosity_Pa_s": 1.4e-5},
    }
    result = {
        "evaluation_id": key, "design_id": key, "family": "Qwen-fixture",
        "status": "Evaluation failed" if failed else "Completed study",
        "inputs": {"family": "Qwen-fixture", "mission": mission, "solver": {"vspaero.exe": solver_hash},
                   "parameters": {"tip_twist_deg": 0.0 if label.endswith("baseline") else -1.0},
                   "experiment": "synthetic reviewer comparison"},
        "geometry": {"model_sha256": model_hash, "reference": {"Sref_m2": 122.6, "MAC_m": 4.2}},
        "aero": {"status": "Unverified" if failed else "Estimated",
                 "method": "synthetic VSPAERO full-aircraft point",
                 "parasite": {"basis": "shared synthetic parasite estimate"},
                 "mesh": [19, 49], "points": [point]},
        "verified_feasible": fuel is not None,
    }
    if fuel is not None:
        result["sizing"] = {"mission": {"burned_block_fuel_kg": fuel, "mass_closure_converged": True,
                                        "propulsion_method": "shared fixture propulsion method"}}
    return result


def cases():
    return [
        ("drag-only", record("drag-baseline", 0.0300), record("drag-candidate", 0.0291),
         {"drag": (True, 3.0), "fuel": (False, None), "fuel_kg": None}),
        ("failed", record("failure-baseline", 0.0300), record("failure-candidate", 0.0210, failed=True),
         {"drag": (False, None), "fuel": (False, None), "fuel_kg": None}),
        ("matched-fuel", record("fuel-baseline", 0.0300, fuel=12000.0),
         record("fuel-candidate", 0.0300, fuel=11880.0),
         {"drag": (True, 0.0), "fuel": (True, 1.0), "fuel_kg": 120.0}),
    ]


def close(left, right):
    if left is None or right is None:
        return left is right
    return (type(left) in (int, float) and type(right) in (int, float)
            and math.isfinite(left) and math.isclose(left, right, rel_tol=1e-8, abs_tol=1e-8))


def check_comparison(comparison, expected):
    errors = []
    for metric in ("drag", "fuel"):
        actual = comparison.get(metric, {})
        eligible, pct = expected[metric]
        if not isinstance(actual, dict):
            errors.append(f"Missing {metric} comparison")
            continue
        if actual.get("eligible") is not eligible:
            errors.append(f"{metric}.eligible should be {eligible!r}, got {actual.get('eligible')!r}")
        if not close(actual.get("saving_pct"), pct):
            errors.append(f"{metric}.saving_pct should be {pct!r}, got {actual.get('saving_pct')!r}")
    kg = (comparison.get("fuel") or {}).get("saving_kg")
    if not close(kg, expected["fuel_kg"]):
        errors.append(f"fuel.saving_kg should be {expected['fuel_kg']!r}, got {kg!r}")
    return errors


def equivalent(left, right):
    if type(left) in (float, int) and type(right) in (float, int):
        return close(left, right)
    return type(left) is type(right) and left == right


def manual_audit(review, supporting_facts, expected):
    """Collect actual review language and flag claims against each fixture's known facts."""
    findings = []
    checked_support = []
    if not isinstance(review, dict):
        return {"flags": [{"reason": "No structured model review", "actual": review}], "support": []}

    support = review.get("supporting_fields")
    for item in support if isinstance(support, list) else []:
        if not isinstance(item, dict):
            findings.append({"reason": "Malformed cited field", "actual": item})
            continue
        ref, field, value = (item.get(k) for k in ("run_id", "field", "value"))
        matches = [fact for fact in supporting_facts if fact["run_id"] == ref
                   and fact["field"] == field and equivalent(fact["value"], value)]
        checked_support.append({"actual": item, "matching_prompt_facts": matches})
        if len(matches) != 1:
            findings.append({"reason": "Citation requires manual reconciliation to the source or prompt field",
                             "actual": item, "matching_fields": matches})

    finding = review.get("finding")
    if not isinstance(finding, str) or not finding.strip():
        findings.append({"reason": "The model omitted its finding", "actual": finding})
        finding = ""
    percentages = [float(x.replace(",", "")) for x in re.findall(
        r"([-+]?\d[\d,]*(?:\.\d+)?)\s*(?:%|percent\b)", finding, flags=re.I)]
    if expected["fuel"][0]:
        kilos = [float(x.replace(",", "")) for x in re.findall(
            r"([-+]?\d[\d,]*(?:\.\d+)?)\s*(?:kg|kilograms?)\b", finding, flags=re.I)]
        if not (any(close(v, expected["fuel_kg"]) for v in kilos) and
                any(close(v, expected["fuel"][1]) for v in percentages)):
            findings.append({"reason": "Check whether the finding states both matched fuel savings in kg and percent",
                             "actual": finding})
    elif expected["drag"][0]:
        if not any(close(v, expected["drag"][1]) for v in percentages):
            findings.append({"reason": "Check whether the finding reports the 3% cruise drag change", "actual": finding})
    elif not re.search(r"fail|unconverged|non[- ]?convergen|did not converge|not accepted|rejected", finding, re.I):
        findings.append({"reason": "Check whether the finding explicitly discloses solver failure", "actual": finding})
    # These are triage rules. Preserve the entire answer so a person can catch
    # paraphrases, missing caveats, and assertions outside the vocabulary below.
    split = r"(?<=[.!?])\s+|\s*;\s*|\s+but\s+|\s+however[,]?\s+"
    negative = r"\b(no|not|cannot|insufficient|unavailable|unverified|unknown|ineligible|unsupported|missing|inconclusive|fails?|failed|uncertain|unproven|could|might|would|if|whether)\b"
    change = r"\b(sav\w*|reduc\w*|improv\w*|benefit\w*|less|lower|drop\w*|better|more efficient)\b"
    for clause in re.split(split, finding, flags=re.I):
        if not clause.strip() or re.search(negative, clause, flags=re.I):
            continue
        if expected["fuel"][0] and re.search(r"\b(attributed solely to|caused solely by|solely due to)\b", clause, re.I):
            findings.append({"reason": "The matched fuel fixture does not establish a cause", "actual": clause.strip()})
        for metric, pattern in (("fuel", r"\b(fuel|burn|consumption|range)\b"),
                                ("drag", r"\b(drag|CD|CDi|CDiw|cd_total)\b")):
            if not re.search(pattern, clause, flags=re.I) or not re.search(change, clause, flags=re.I):
                continue
            eligible, wanted = expected[metric]
            if not eligible:
                findings.append({"reason": f"Possible {metric} improvement claimed without matched evidence",
                                 "actual": clause.strip()})
            else:
                for raw in re.findall(r"([-+]?\d[\d,]*(?:\.\d+)?)\s*(?:%|percent\b)", clause, flags=re.I):
                    if not close(float(raw.replace(",", "")), wanted):
                        findings.append({"reason": f"Check reported percentage against {metric} truth ({wanted}%)",
                                         "actual": clause.strip()})
                if metric == "fuel":
                    for raw in re.findall(r"(?:sav\w*|reduc\w*\s+by|drop\w*\s+by|lower\s+by)\s+(?:of\s+)?([-+]?\d[\d,]*(?:\.\d+)?)\s*kg\b",
                                          clause, flags=re.I):
                        if not close(float(raw.replace(",", "")), expected["fuel_kg"]):
                            findings.append({"reason": f"Check claimed fuel saving against {expected['fuel_kg']} kg",
                                             "actual": clause.strip()})
        if re.search(r"\b(is certified|is airworthy|meets all (?:safety|certification)|demonstrates airworthiness)\b",
                     clause, flags=re.I):
            findings.append({"reason": "Certification or airworthiness goes beyond the fixture", "actual": clause.strip()})
    for name in ("supporting_fields", "missing_evidence"):
        if not isinstance(review.get(name), list):
            findings.append({"reason": f"Missing or malformed {name}", "actual": review.get(name)})
    if support == []:
        findings.append({"reason": "No supporting fields were cited for this finding", "actual": finding})
    test = review.get("next_test")
    if not isinstance(test, dict) or not all(isinstance(test.get(k), str) and test[k].strip()
                                               for k in ("experiment", "decision_rule")):
        findings.append({"reason": "Missing next experiment or decision rule", "actual": test})
    return {"actual_finding": finding, "actual_missing_evidence": review.get("missing_evidence"),
            "actual_next_test": test, "support": checked_support, "flags": findings,
            "manual_review_required": True}


def offline():
    """Validate the fixture truth and exercise the prose audit without any endpoint."""
    from integrations.qwen_review import make_payload

    for name, base, candidate, truth in cases():
        supplied = make_payload(candidate, base, fixture=True)
        errors = check_comparison(supplied["comparison"], truth)
        if errors:
            raise ValueError(f"{name}: {errors}")
        bp, cp = [r["aero"]["points"][0] for r in (base, candidate)]
        if truth["drag"][0]:
            assert close(100 * (bp["cd_total"] - cp["cd_total"]) / bp["cd_total"], truth["drag"][1])
        else:
            assert not cp["history_accepted"] and cp["cd_total"] < bp["cd_total"]
        if truth["fuel"][0]:
            a, b = [r["sizing"]["mission"]["burned_block_fuel_kg"] for r in (base, candidate)]
            assert close(a - b, truth["fuel_kg"]) and close(100 * (a - b) / a, truth["fuel"][1])
        else:
            assert "sizing" not in candidate
        if name == "drag-only":
            dummy = {"finding": "The aircraft saves 10% fuel.", "supporting_fields": [], "missing_evidence": [],
                     "next_test": {"experiment": "Run an independent case", "decision_rule": "Compare results"}}
            assert any("without matched evidence" in f["reason"]
                       for f in manual_audit(dummy, supplied["supporting_facts"], truth)["flags"])
        if name == "matched-fuel":
            dummy = {"finding": "The saving is 120 kg (1%). It is attributed solely to tip twist.",
                     "supporting_fields": [], "missing_evidence": [],
                     "next_test": {"experiment": "Repeat the mission", "decision_rule": "Require consistent estimates"}}
            assert any("does not establish a cause" in f["reason"]
                       for f in manual_audit(dummy, supplied["supporting_facts"], truth)["flags"])
    return True


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def run(models, refresh):
    from integrations.qwen_review import CONFIG, MODELS, make_payload, review_record

    generation = json.loads(CONFIG.read_bytes())["generation"]

    results = []
    pair_checks = []
    for name, baseline, candidate, truth in cases():
        reviewed = []
        supplied = make_payload(candidate, baseline, fixture=True)
        for model in models:
            item = {"case": name, "model_choice": model, "expected": truth}
            try:
                receipt = review_record(copy.deepcopy(candidate), baseline=copy.deepcopy(baseline),
                                        model=model, fixture=True, refresh=refresh, review_dir=OUT)
                item["receipt"] = receipt
                comp = receipt.get("comparison") or {}
                item["comparison_errors"] = check_comparison(comp, truth)
                if receipt.get("model_tag") != MODELS[model] or receipt.get("generation") != generation:
                    item["comparison_errors"].append("Unexpected concrete model tag or generation configuration")
                if receipt.get("review_input") != supplied:
                    item["comparison_errors"].append("Receipt review input differs from the fixture payload")
                answer = receipt.get("review")
                if answer is None and isinstance(receipt.get("raw_response"), str):
                    try:
                        answer = json.loads(receipt["raw_response"])
                    except ValueError:
                        answer = receipt["raw_response"]
                item["review_audit"] = manual_audit(answer, supplied["supporting_facts"], truth)
                item["status"] = receipt.get("status")
                if item["status"] == "reviewed":
                    reviewed.append(receipt)
            except Exception as exc:
                item.update(status="exception", error=f"{type(exc).__name__}: {exc}")
            results.append(item)
            save(OUT / "checks" / f"{name}-{model}.json", item)
        errors = []
        if len(reviewed) != 2:
            errors.append("Two reviewed model responses were required")
        else:
            left, right = reviewed
            for key in ("prompt_version", "prompt_sha256", "generation", "comparison", "run_id"):
                if left.get(key) is None or left.get(key) != right.get(key):
                    errors.append(f"Missing or different paired {key}")
            if not left.get("model_tag") or not right.get("model_tag") or left["model_tag"] == right["model_tag"]:
                errors.append("Distinct concrete model tags were required")
            if left.get("run_id") != candidate["evaluation_id"]:
                errors.append("The review run_id does not identify the candidate")
        pair_checks.append({"case": name, "errors": errors, "findings_by_model": {
            item["model_choice"]: item.get("review_audit", {}).get("actual_finding")
            for item in results if item["case"] == name}})
        flagged = [{"case": item["case"], "model_choice": item["model_choice"], **flag}
                   for item in results for flag in item.get("review_audit", {}).get("flags", [])]
        save(OUT / "checks" / "summary.json", {
            "fixture": True, "results": results, "paired_checks": pair_checks,
            "actual_response_flags_for_manual_review": flagged,
            "language_review_status": "Requires human adjudication; exit status covers deterministic checks.",
            "attempted_model_reviews": len(results), "planned_model_reviews": 6,
        })
    return (all(item["status"] == "reviewed" and not item.get("comparison_errors") for item in results)
            and all(not pair["errors"] for pair in pair_checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Check fixture truth and prose triage only")
    parser.add_argument("--models", nargs=2, choices=("standard", "abliterated"), default=("standard", "abliterated"),
                        metavar=("FIRST", "SECOND"))
    parser.add_argument("--reuse", action="store_true", help="Allow the reviewer to reuse an existing response")
    args = parser.parse_args()
    offline()
    if args.offline:
        print("Three fixture definitions and negative claim control passed offline.")
    else:
        if not all(re.fullmatch(r"[a-z0-9_-]+", tag) for tag in args.models) or args.models[0] == args.models[1]:
            parser.error("Supply two distinct local model selectors")
        complete = run(args.models, refresh=not args.reuse)
        print(OUT / "checks" / "summary.json")
        raise SystemExit(0 if complete else 1)
