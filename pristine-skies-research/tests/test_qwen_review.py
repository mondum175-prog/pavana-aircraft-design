"""Offline tests for the advisory boundary and saved-run integration."""

import contextlib
import copy
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from check_qwen_live import cases
from integrations import qwen_review as qwen


class QwenReviewTests(unittest.TestCase):
    def evidence(self, run, baseline):
        return qwen.make_payload(run, baseline, fixture=True)

    def small_run(self, run):
        run = copy.deepcopy(run)
        run["evaluation_id"] = qwen.identity(run["inputs"])
        return run

    def response(self, request, _timeout=None):
        evidence = json.loads(request["messages"][1]["content"])
        facts = evidence["supporting_facts"]
        if evidence["comparison"]["fuel"]["eligible"]:
            facts = [fact for fact in facts if fact["field"] == "mission.burned_block_fuel_kg"]
        else:
            facts = facts[:2]
        return {"done": True, "model": request["model"], "message": {"content": json.dumps({
            "finding": "Limited advisory result.", "supporting_fields": facts,
            "missing_evidence": ["Measure mission fuel."],
            "next_test": {"experiment": "Repeat the trim point.", "decision_rule": "Require accepted trim."},
        })}}

    def test_different_reference_area_disables_drag_comparison(self):
        for case in cases():
            run, baseline = copy.deepcopy(case[1]), copy.deepcopy(case[2])
            compare = self.evidence(run, baseline)["comparison"]["drag"]
            if compare["eligible"]:
                run["geometry"]["reference"]["Sref_m2"] *= 1.02
                changed = self.evidence(run, baseline)["comparison"]["drag"]
                self.assertFalse(changed["eligible"])
                self.assertIsNone(changed["saving_pct"])
                return
        self.fail("No baseline drag fixture passed its comparison")

    def test_wrong_mission_and_boolean_fuel_stay_ineligible(self):
        run, baseline = next((case[1], case[2]) for case in cases()
                             if self.evidence(case[1], case[2])["comparison"]["fuel"]["eligible"])
        mismatch = copy.deepcopy(run)
        mismatch["inputs"]["mission"]["range_m"] -= 1000
        comparison = self.evidence(mismatch, baseline)["comparison"]["fuel"]
        self.assertFalse(comparison["eligible"])
        self.assertIsNone(comparison["saving_kg"])
        invalid = copy.deepcopy(run)
        invalid["sizing"]["mission"]["burned_block_fuel_kg"] = True
        self.assertFalse(self.evidence(invalid, baseline)["comparison"]["fuel"]["eligible"])

    def test_review_errors_retry_without_touching_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            run, _ = next((case[1], case[2]) for case in cases() if "fail" in case[0])
            run = self.small_run(run)
            artifact = home / run["evaluation_id"][:20] / "result.json"
            qwen.save(artifact, run)
            original = artifact.read_bytes()
            with patch.object(qwen, "EVALUATIONS", home):
                committed = qwen.find_run(run["evaluation_id"])
            with patch.object(qwen, "chat", side_effect=ConnectionRefusedError("offline")):
                failed = qwen.review_record(committed, review_dir=home / "reviews")
            self.assertEqual(failed["status"], "retryable")
            self.assertIn("offline", qwen.read(failed["receipt"])["error"])
            with patch.object(qwen, "chat", side_effect=self.response):
                accepted = qwen.review_record(committed, review_dir=home / "reviews")
            self.assertEqual(accepted["status"], "reviewed")
            self.assertEqual(accepted["receipt"], failed["receipt"])
            self.assertEqual(artifact.read_bytes(), original)

    def test_unsupported_citation_is_not_accepted(self):
        run, _ = next((case[1], case[2]) for case in cases() if "fail" in case[0])
        payload = self.evidence(run, None)
        good = self.response({"messages": [{}, {"content": json.dumps(payload)}], "model": "demo"})
        bad = json.loads(good["message"]["content"])
        bad["supporting_fields"][0]["value"] = "verified"
        with self.assertRaisesRegex(qwen.ReviewError, "Unsupported"):
            qwen.validate_response(json.dumps(bad), payload)

    def test_aircraft_cli_reviews_failure_only_after_saved_and_unlocked(self):
        app = importlib.import_module("run")
        run, _ = next((case[1], case[2]) for case in cases() if "fail" in case[0])
        run = self.small_run(run)
        calls = []
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / "evaluation.json"
            run["attempt"] = str(raw.parent)

            @contextlib.contextmanager
            def lock(_path):
                calls.append("lock")
                yield
                calls.append("unlock")

            def evaluate(*args, **kwargs):
                qwen.save(raw, run)
                calls.append("saved")
                return run

            def review(record, *args, **kwargs):
                self.assertEqual(qwen.read(raw), record)
                calls.append("review")
                return {"status": "retryable", "receipt": "fixture-review"}

            argv = ["run.py", "evaluate", "--family", "PS-RL-B00", "--qwen-model", "standard"]
            with (patch.object(sys, "argv", argv), patch.object(app, "evaluate", side_effect=evaluate),
                  patch.object(app, "write_dataset"), patch.object(app, "legacy"),
                  patch.dict(sys.modules, {"continuous": type("Continuous", (), {"process_lock": staticmethod(lock)})}),
                  patch.object(qwen, "baseline_for", return_value=None), patch.object(qwen, "review_record", side_effect=review),
                  contextlib.redirect_stdout(io.StringIO())):
                app.main()
        self.assertEqual(calls, ["lock", "saved", "unlock", "review"])


if __name__ == "__main__":
    unittest.main()
