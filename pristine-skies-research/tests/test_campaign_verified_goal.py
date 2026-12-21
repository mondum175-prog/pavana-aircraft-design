"""Synthetic tests for the frontier between archived flags and replayed acceptance."""

from contextlib import closing, nullcontext
from pathlib import Path
import sqlite3
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from integrations import a71_dispatch as dispatch
from integrations import campaign_verified_goal as goal
from ps.core import digest, identity, save


POLICY = {
    "version": goal.VERSION,
    "mandatory": ["mission", "geometry", "competitive_mission_comparison"],
    "requirements": {key: {} for key in ("mission", "geometry", "competitive_mission_comparison", "sensitivity_airports")},
    "comparison_model": {"win_rule": {"candidate_fuel_flow_scale": 1.05, "comparator_fuel_flow_scale": .95,
                                      "minimum_improvement_fraction": .01, "minimum_comparator_wins": 1},
                         "comparators": {"reference": {}}},
}
JOB_ID = "MK-II-A-0000001"


class GoalTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.workspace = Path(temp.name).resolve()
        self.fleet = self.workspace / goal.RUNS / "registered"
        self.candidate = "1" * 64
        self.record = self.fleet / "records" / f"{JOB_ID}.json"
        self.archive = self.fleet / "archives" / f"{JOB_ID}.zip"
        self.archive.parent.mkdir(parents=True)
        self.archive.write_bytes(b"synthetic test archive, mocked evaluator")
        save(self.record, {"fixture": True})
        self.plan = self.fleet / "plan.json"
        registered = {"registry": {"version": "3.2.0"},
                      "simulation_benchmark": {"version": goal.VERSION, "sha256": goal.POLICY_SHA256},
                      "snapshot_hashes": {}}
        save(self.plan, {**registered, "identity": identity(registered)})
        script = self.workspace / goal.BENCHMARK / "evaluate.py"
        script.parent.mkdir(parents=True)
        script.write_text("raise AssertionError('fixture evaluator must be mocked')\n", encoding="utf-8")
        with closing(sqlite3.connect(self.fleet / "fleet.sqlite3")) as db, db:
            db.execute("""CREATE TABLE jobs (job_id TEXT, family TEXT, candidate_sha256 TEXT, status TEXT,
                                             archive_path TEXT, archive_sha256 TEXT, record_path TEXT, record_sha256 TEXT)""")
            db.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?)",
                       (JOB_ID, "MK-II-A", self.candidate, "completed", self.archive.relative_to(self.fleet).as_posix(),
                        digest(self.archive), self.record.relative_to(self.fleet).as_posix(), digest(self.record)))
        self.packet = self.fleet / "evidence" / self.candidate / "packet.json"
        self.attachment = self.packet.parent / "source.json"
        for patcher in (patch.object(goal, "FLEET_MODEL_PINS", {}), patch.object(goal, "read_policy", return_value=POLICY)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_full_packet(self):
        save(self.attachment, {"fixture": True})
        references = [{"path": self.attachment.name, "sha256": digest(self.attachment)}]
        save(self.packet, {"benchmark_version": goal.VERSION, "benchmark_sha256": goal.POLICY_SHA256,
                          "candidate_sha256": self.candidate, "archive_sha256": digest(self.archive),
                          "artifacts": {key: references for key in goal.REQUIRED_DOMAINS},
                          "evidence": {key: {"fixture": True} for key in goal.REQUIRED_DOMAINS}})

    def demonstrate(self, *_args):
        return {
            "benchmark_version": goal.VERSION, "benchmark_sha256": goal.POLICY_SHA256, "campaign": self.fleet.name,
            "job_id": JOB_ID, "candidate_sha256": self.candidate, "source_archive_sha256": digest(self.archive),
            "input_sha256": digest(self.packet), "passed_simulation_benchmark": True,
            "results": {"mission": {"status": "pass"}, "geometry": {"status": "pass"},
                        "sensitivity_airports": {"status": "advisory"},
                        "competitive_mission_comparison": {"status": "pass", "comparisons": {
                            "reference": {"passed": True, "threshold_kg": 14850.0}}}},
            "mission": {"candidate_nominal": {"dispatch_screen_pass": True, "fuel_flow_scale": 1,
                                             "burned_block_fuel_kg": 13800.0},
                        "candidate_adverse": {"dispatch_screen_pass": True, "fuel_flow_scale": 1.05,
                                              "burned_block_fuel_kg": 14400.0},
                        "reference_aircraft": {"reference": {
                            "nominal": {"dispatch_screen_pass": True},
                            "adverse": {"dispatch_screen_pass": True, "fuel_flow_scale": .95, "burned_block_fuel_kg": 15000.0}}}},
        }

    def test_plain_pass_flag_and_generated_packet_cannot_complete(self):
        save(self.fleet / "verification/candidates" / f"{JOB_ID}.json", {"passed_simulation_benchmark": True})
        save(self.fleet / "verification/generated" / JOB_ID / "packet.json", {"evidence": {"geometry": {"span": 36}}})
        with patch.object(goal, "replay_evaluator") as replay:
            self.assertIsNone(goal.verified_goal(self.workspace, goal.POLICY_SHA256))
        replay.assert_not_called()

    def test_verified_replay_retains_evidence_identity(self):
        self.write_full_packet()
        with patch.object(goal, "replay_evaluator", side_effect=self.demonstrate) as replay:
            receipt = goal.verified_goal(self.workspace, goal.POLICY_SHA256)
        replay.assert_called_once()
        self.assertEqual(receipt["input_sha256"], digest(self.packet))
        self.assertEqual(receipt["record_sha256"], digest(self.record))
        self.assertEqual(receipt["fuel"]["adverse_kg"], 14400)
        self.assertEqual(receipt["passed_mandatory_gates"], sorted(POLICY["mandatory"]))

    def test_wrong_gate_or_fuel_threshold_rejects_replayed_positive_flag(self):
        self.write_full_packet()
        failed = self.demonstrate()
        failed["results"]["geometry"]["status"] = "missing"
        outside = self.demonstrate()
        outside["mission"]["candidate_adverse"]["burned_block_fuel_kg"] = 14900.0
        for scores in (failed, outside):
            with self.subTest(scores=scores), patch.object(goal, "replay_evaluator", return_value=scores):
                self.assertIsNone(goal.verified_goal(self.workspace, goal.POLICY_SHA256))

    def test_changed_evidence_rejected_even_after_a_positive_replay(self):
        self.write_full_packet()

        def changed(*args):
            result = self.demonstrate(*args)
            save(self.attachment, {"changed": True})
            return result

        with patch.object(goal, "replay_evaluator", side_effect=changed):
            self.assertIsNone(goal.verified_goal(self.workspace, goal.POLICY_SHA256))


class StandaloneNativeDispatchTests(unittest.TestCase):
    def test_marker_binds_pinned_benchmark_and_mode(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            policy = folder / "benchmark.v1.json"
            policy.write_bytes(b"frozen policy fixture")
            marker = folder / "full-aircraft-mode.json"
            pin = digest(policy)
            with (patch.object(dispatch, "BENCHMARK", folder),
                  patch.object(dispatch, "FULL_AIRCRAFT_MODE", marker),
                  patch.object(dispatch, "POLICY_SHA256", pin)):
                self.assertFalse(dispatch.standalone_enabled())
                save(marker, {"mode": "full_aircraft", "benchmark_sha256": "0" * 64})
                with self.assertRaises(ValueError):
                    dispatch.standalone_enabled()
                save(marker, {"mode": "full_aircraft", "benchmark_sha256": pin})
                self.assertTrue(dispatch.standalone_enabled())
                policy.write_bytes(b"replaced policy")
                with self.assertRaises(ValueError):
                    dispatch.standalone_enabled()

    def test_standalone_keeps_disk_and_memory_guards(self):
        with (patch.object(dispatch, "read_state", side_effect=AssertionError("read an airfoil status")),
              patch.object(dispatch.shutil, "disk_usage") as disk,
              patch.object(dispatch, "physical_used") as ram):
            disk.return_value = SimpleNamespace(free=dispatch.RESERVE_BYTES + 1)
            ram.return_value = dispatch.RAM_LIMIT_BYTES - dispatch.RAM_PACKET_BYTES
            self.assertEqual(dispatch.admission({"state": "stopped"}), "Master Research state is stopped")
            self.assertIsNone(dispatch.admission({"state": "stopped"}, standalone=True))
            ram.return_value += 1
            self.assertIn("memory", dispatch.admission({}, standalone=True))
            disk.return_value = SimpleNamespace(free=dispatch.RESERVE_BYTES - 1)
            self.assertIn("storage", dispatch.admission({}, standalone=True))

    def test_standalone_dispatch_uses_independent_goal_and_no_master_status(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)

            def read(path, default=None):
                self.assertNotEqual(path, dispatch.MASTER / "status.json")
                return default

            with (patch.object(dispatch, "NATIVE_WORK", folder),
                  patch.object(dispatch, "STOP", folder / "STOP"),
                  patch.object(dispatch, "lease", return_value=nullcontext(True)),
                  patch.object(dispatch, "standalone_enabled", return_value=True),
                  patch.object(dispatch, "verified_goal", return_value=None) as independent,
                  patch.object(dispatch, "read_state", side_effect=read),
                  patch.object(dispatch, "baseline_evaluation", return_value={}),
                  patch.object(dispatch, "active_wing_handoff", return_value=None),
                  patch.object(dispatch, "admission", return_value=None) as admit,
                  patch.object(dispatch, "launch") as launch):
                self.assertEqual(dispatch.dispatch(folder, once=True), 0)
                independent.assert_called_once_with(dispatch.WORKSPACE, dispatch.POLICY_SHA256)
                admit.assert_called_once_with({}, standalone=True)
                launch.assert_called_once()
                self.assertEqual(launch.call_args.kwargs["admission_mode"], "standalone_full_aircraft")


if __name__ == "__main__":
    unittest.main()
