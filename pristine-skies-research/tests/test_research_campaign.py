"""Exercise persistence, resource gates and geometry lineage without starting a worker."""

from contextlib import closing
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from integrations import campaign_geometry as geo
from integrations import research_campaign as campaign


class CampaignTests(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.home = Path(home.name)
        self.connection = campaign.connect(self.home)
        self.addCleanup(self.connection.close)
        self.config = campaign.read(campaign.SETTINGS)
        self.snapshot = {"facts": {"scope": "test only"}, "source_sha256": {}}
        self.command("start", 10)

    def command(self, action, at):
        with self.connection:
            campaign.change_control(self.connection, action, self.config, at)

    def test_queue_stays_deduplicated_and_pause_preserves_work(self):
        with self.connection:
            self.assertEqual(campaign.queue_evidence(self.connection, self.snapshot, 10), 12)
            self.assertEqual(campaign.queue_evidence(self.connection, self.snapshot, 10), 0)
        self.command("pause", 11)
        self.assertIsNone(campaign.claim(self.connection, 11))
        self.command("resume", 12)
        item = campaign.claim(self.connection, 12)
        self.assertEqual(item["role"], "coordinator")
        self.command("stop", 13)
        self.assertIsNone(campaign.claim(self.connection, 13))
        with self.assertRaisesRegex(ValueError, "Use RESUME"):
            self.command("start", 14)
        self.command("resume", 14)
        self.assertEqual(campaign.claim(self.connection, 14)["role"], "red_team")
        self.assertEqual(self.connection.execute("SELECT count(*) FROM jobs").fetchone()[0], 12)

    def test_recovery_commits_receipt_or_records_interruption(self):
        with self.connection:
            campaign.queue_evidence(self.connection, self.snapshot, 10)
        completed = campaign.claim(self.connection, 12)
        interrupted = campaign.claim(self.connection, 12)
        path = self.home / "advice" / completed["id"] / "attempt-1.json"
        campaign.save(path, {"id": completed["id"], "attempt": 1, "status": "completed"})
        with closing(campaign.connect(self.home)) as restarted:
            campaign.recover_claims(restarted, self.home, self.config)
            prior = restarted.execute("SELECT state,attempts,receipt FROM jobs WHERE id=?", (completed["id"],)).fetchone()
            self.assertEqual(tuple(prior), ("completed", 1, str(path)))
            queued = restarted.execute("SELECT state,attempts,receipt FROM jobs WHERE id=?", (interrupted["id"],)).fetchone()
            self.assertEqual(tuple(queued)[:2], ("queued", 1))
            self.assertEqual(campaign.read(queued["receipt"])["classification"], "interrupted_research_attempt")

    def test_expired_campaign_cannot_admit_more_work(self):
        with self.connection:
            campaign.queue_evidence(self.connection, self.snapshot, 10)
        expired = 10 + self.config["duration_days"] * 86400
        self.assertIsNone(campaign.claim(self.connection, expired))
        with self.assertRaisesRegex(ValueError, "window ended"):
            self.command("resume", expired)

    def test_archived_cases_keep_their_schedule_and_do_not_consume_master_batches(self):
        cases = [
            {"run_id": f"{index:064x}", "artifact_sha256": "a" * 64,
             "facts": {"solver_status": "history rejected"}, "role": "twist"}
            for index in (1, 2, 3)
        ]
        deadline = 7 * 86400
        with self.connection:
            for index in range(campaign.MASTER_BATCH_LIMIT):
                campaign.queue_evidence(self.connection, {"facts": {"master": index}}, 10)
            self.assertEqual(campaign.queue_archived_reviews(self.connection, cases, 10, deadline), 3)
            self.assertEqual(campaign.queue_archived_reviews(self.connection, cases, 30, deadline), 0)
        rows = self.connection.execute("SELECT run_id,scheduled_at FROM archive_reviews ORDER BY scheduled_at").fetchall()
        self.assertEqual(campaign.master_batch_count(self.connection), campaign.MASTER_BATCH_LIMIT)
        self.assertEqual(rows[0]["scheduled_at"], 10)
        self.assertLess(rows[-1]["scheduled_at"], deadline - 600)
        self.assertGreaterEqual(rows[1]["scheduled_at"] - rows[0]["scheduled_at"], campaign.MIN_ARCHIVE_SPACING_S)
        roles = self.connection.execute("SELECT jobs.role FROM jobs JOIN archive_reviews USING(evidence_id) ORDER BY jobs.role").fetchall()
        self.assertEqual([row[0] for row in roles], ["red_team"] * 3 + ["twist"] * 3)

    def test_continuous_activation_survives_old_deadline_and_manual_pause(self):
        after_cutoff = 11 + self.config["duration_days"] * 86400
        self.command("continuous", after_cutoff)
        with self.connection:
            candidate = campaign.queue_screening_iteration(self.connection, after_cutoff,
                                                            self.config["frozen_benchmark_sha256"])
        self.assertTrue(candidate)
        self.assertIsNone(campaign.status(self.connection, self.home, self.config)["deadline"])
        item = campaign.claim(self.connection, after_cutoff)
        self.assertEqual(campaign.json.loads(item["evidence"])["candidate_id"], candidate)
        self.command("pause", after_cutoff + 1)
        self.assertIsNone(campaign.claim(self.connection, after_cutoff + 1))
        self.command("resume", after_cutoff + 2)
        self.assertEqual(campaign.claim(self.connection, after_cutoff + 2)["role"], "red_team")

    def test_screen_jobs_checkpoint_compressed_results_and_bound_pending_work(self):
        self.command("continuous", 11)
        with self.connection:
            first = campaign.queue_screening_iteration(self.connection, 11, self.config["frozen_benchmark_sha256"])
            second = campaign.queue_screening_iteration(self.connection, 11, self.config["frozen_benchmark_sha256"])
            self.assertIsNone(campaign.queue_screening_iteration(self.connection, 11, self.config["frozen_benchmark_sha256"]))
        self.assertNotEqual(first, second)
        item = campaign.claim(self.connection, 11)
        result = {"id": item["id"], "attempt": 1, "status": "completed"}
        artifact = campaign.receipt_path(self.home, item["id"], 1, True)
        campaign.save_receipt(artifact, result)
        campaign.recover_claims(self.connection, self.home, self.config)
        self.assertEqual(campaign.read_receipt(artifact), result)
        stored = self.connection.execute("SELECT state,receipt FROM jobs WHERE id=?", (item["id"],)).fetchone()
        self.assertEqual(tuple(stored), ("completed", str(artifact)))
        self.assertEqual(campaign.master_batch_count(self.connection), 0)

    def test_verified_goal_state_prevents_claims_restart_and_expiry(self):
        self.command("continuous", 11)
        with self.connection:
            campaign.queue_screening_iteration(self.connection, 11, self.config["frozen_benchmark_sha256"])
        self.assertTrue(campaign.record_verified_goal(self.connection, self.home, {"simulated_independent_gate": True}))
        self.assertIsNone(campaign.claim(self.connection, 13))
        self.assertEqual(campaign.status(self.connection, self.home, self.config)["state"], "goal_met")
        with self.assertRaisesRegex(ValueError, "benchmark acceptance"):
            self.command("resume", 14)

    def test_expired_worker_checkpoints_and_writes_end_report(self):
        expired = 11 + self.config["duration_days"] * 86400
        with patch.object(campaign.time, "time", return_value=expired):
            campaign.run_worker(self.home, self.config)
        self.assertEqual(campaign.read(self.home / "status.json")["state"], "expired")
        self.assertTrue((self.home / "CAMPAIGN_REPORT.md").is_file())

    def test_status_lock_preserves_queue_and_cleans_temporary_file(self):
        with (patch.object(campaign.os, "replace", side_effect=PermissionError) as replace,
              patch.object(campaign.time, "sleep"), patch.object(campaign.sys, "stderr", StringIO())):
            self.assertEqual(campaign.observe(self.connection, self.home, self.config)["state"], "running")
        self.assertEqual(replace.call_count, 6)
        self.assertEqual(list(self.home.glob("status.json.tmp-*")), [])
        campaign.observe(self.connection, self.home, self.config)
        self.assertEqual(campaign.read(self.home / "status.json")["state"], "running")

    def test_resources_fail_closed_and_foreground_downgrades_full(self):
        samples = {"idle_s": 3, "disk_free_gib": 29, "ram_free_gib": 22}
        self.assertEqual(campaign.admission(self.config, "full", samples), ("schoolwork", None))
        self.assertEqual(campaign.admission(self.config, "full", dict(samples, idle_s=600)), ("full", None))
        self.assertIsNotNone(campaign.admission(self.config, "full", dict(samples, disk_free_gib=2))[1])
        self.assertIsNotNone(campaign.admission(self.config, "full", dict(samples, ram_free_gib=None))[1])

    def test_model_cannot_cite_an_unknown_evidence_field(self):
        content = '{"hypothesis":"Test uncertainty.","source_fields":["missing"],"next_experiment":"Repeat",' \
                  '"decision_rule":"Compare","blocking_unknowns":["Drag"]}'
        with self.assertRaisesRegex(ValueError, "unknown evidence"):
            campaign.validate_advice(content, self.snapshot["facts"])

    def test_review_flags_cross_dataset_aircraft_claim(self):
        recorded = {"hypothesis": "A-71 can achieve the mission without requiring verified aerodynamic validation.",
                    "next_experiment": "Use the NASA CRM as the forward evidence for the inverse replay.",
                    "decision_rule": "If inverse replay meets the target, proceed.",
                    "source_fields": ["inverse_replay", "forward_reference"]}
        self.assertEqual(len(campaign.screen_advice(recorded)), 2)

    def test_geometry_conflicts_and_candidate_fingerprints(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            geo.combine(("a", "b"), {"a": {"x": 1}, "b": {"x": 2}})
        rows = geo.variant_rows(42, self.config["frozen_benchmark_sha256"])
        self.assertEqual(len(rows), len({row["candidate_id"] for row in rows}))
        self.assertTrue(all(row["geometry"]["geometry_screen_pass"] for row in rows))
        self.assertTrue(all(row["parent_id"] == rows[0]["candidate_id"] for row in rows[1:]))
        self.assertTrue(all(row["drag"] is None and row["burned_block_fuel_kg"] is None for row in rows))


if __name__ == "__main__":
    unittest.main()
