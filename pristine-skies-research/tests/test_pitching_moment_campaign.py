"""Checkpoint tests for the live pitching-moment orchestrator."""
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from integrations import pitching_moment_campaign as campaign
from integrations.pitching_moment_campaign import enqueue, open_queue, statistics
from ps.core import digest, identity


class CheckpointTest(unittest.TestCase):
    def test_cpu_budget_counts_only_live_fresh_aircraft_workers(self):
        now = datetime.now(timezone.utc).isoformat()
        fleet = {"status": "running", "updated_utc": "2026-01-01T00:00:00+00:00",
                 "active": [{"pid": 101}, {"pid": 102}]}
        aircraft = {"phase": "native_solver_active", "updated_utc": now, "child_pid": 103}
        with patch.object(campaign, "read_state", side_effect=[fleet, aircraft]), \
                patch.object(campaign, "live_pid", return_value=True) as live:
            self.assertEqual(campaign.external_jobs(), 1)
            live.assert_called_once_with(103)

    def test_approved_migration_preserves_prior_receipts(self):
        with tempfile.TemporaryDirectory() as directory, closing(open_queue(Path(directory) / "queue.sqlite3")) as db:
            pin = {"fixture": "native"}
            previous = {"native": identity(pin), "full_aircraft": digest(campaign.guide.BENCHMARK),
                        "research_protocol": digest(campaign.policy.LEGACY_CONFIG_PATH),
                        "section_template": digest(campaign.viscous.TEMPLATE)}
            with db:
                db.executemany("INSERT INTO pins VALUES (?,?)", previous.items())
            enqueue(db, [("production", 1, {"work": "native", "controls": [1, 2, 3, 4]})])
            points = [{"target_cl": cl, "actual_cl": cl, "cdiw": .005}
                      for cl in (.30, .35, .40)]
            archived = json.dumps({"drag_ratio": .99, "matches_all_lifts": True, "pitch_delta": .03,
                                   "measured": {"points": points}})
            with db:
                db.execute("UPDATE jobs SET state='pitch_rejected',result=?", (archived,))
            current = campaign.bind(db, pin)
            self.assertEqual(current["research_protocol"], digest(campaign.policy.CONFIG_PATH))
            self.assertEqual(campaign.bind(db, pin), current)
            self.assertEqual(db.execute("SELECT count(*) FROM policy_migrations").fetchone()[0], 1)
            public = {"candidate_id": "published", "reference_sha256": "f" * 64,
                      "native_contract": {"lift_tolerance": 2e-5},
                      "points": [{**point, "cdiw": .004} for point in points]}
            updated = campaign.bind(db, pin, public)
            self.assertEqual(campaign.bind(db, pin, public), updated)
            campaign.compare_completed_jobs(db, public)
            candidate = campaign.best_native(db, public)
            self.assertAlmostEqual(candidate["current_drag_ratio"], 1.25)
            self.assertIsNone(campaign.best_native(db, public, improves_everywhere=True))
            self.assertEqual(candidate["result"], archived)
            self.assertEqual(candidate["state"], "pitch_rejected")
            with self.assertRaisesRegex(RuntimeError, "published drag reference changed"):
                campaign.bind(db, pin, {**public, "reference_sha256": "a" * 64})

    def test_recovers_one_running_job_without_duplicating_slots(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.sqlite3"
            with closing(open_queue(path)) as db:
                enqueue(db, [("production", 1, {"work": "native", "controls": [1, 2, 3, 4]})])
                with db:
                    db.execute("UPDATE jobs SET state='running',attempt=1")
                self.assertEqual(db.execute("SELECT count(*) FROM slots").fetchone()[0], 40)
            with closing(open_queue(path)) as db:
                enqueue(db, [("production", 1, {"work": "native", "controls": [1, 2, 3, 4]})])
                row, = db.execute("SELECT state,attempt FROM jobs").fetchall()
                self.assertEqual(tuple(row), ("queued", 1))
                self.assertEqual(statistics(db, "research", 0)["logical"], 10)
                self.assertEqual(statistics(db, "production", 0)["logical"], 30)

    def test_retries_startup_error_but_retains_actual_solver_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.sqlite3"
            with closing(open_queue(path)) as db:
                enqueue(db, [("production", 1, {"key": "import_error"}), ("production", 2, {"key": "solver_error"})])
                with db:
                    db.execute("UPDATE jobs SET state='failed',result=? WHERE slot=1",
                               (json.dumps({"error": "ModuleNotFoundError: No module named 'runner'"}),))
                    db.execute("UPDATE jobs SET state='failed',result=?,attempt=1 WHERE slot=2",
                               (json.dumps({"error": "Native solve did not converge"}),))
            with closing(open_queue(path)) as db:
                self.assertEqual(dict(db.execute("SELECT slot,state FROM jobs")), {1: "queued", 2: "failed"})
                self.assertEqual(db.execute("SELECT count(*) FROM recovered_dispatches").fetchone()[0], 1)
                self.assertEqual(statistics(db, "production", 0)["failed"], 1)


if __name__ == "__main__":
    unittest.main()

