from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from integrations import airfoil_continuous as search


class AirfoilRuntimeScalingTests(unittest.TestCase):
    def test_memory_admission_reserves_for_new_workers_and_shared_load(self):
        with patch.object(search, "physical_memory", return_value=(68_000_000_000, 36_000_000_000)):
            new, resources = search.admission(32, 0)
        self.assertEqual(new, 32)
        self.assertEqual(resources["startup_headroom_bytes"], 14_000_000_000)
        with patch.object(search, "physical_memory", return_value=(68_000_000_000, 24_000_000_000)):
            new, resources = search.admission(32, 16, advisory_requests=1)
        self.assertEqual(new, 0)
        self.assertEqual(resources["active_advisor_reserve_bytes"], 3_000_000_000)
        with patch.object(search, "physical_memory", return_value=(68_000_000_000, 24_000_000_000)):
            new, resources = search.admission(32, 16)
        self.assertEqual(new, 5)
        with patch.object(search, "physical_memory", side_effect=OSError("unavailable")):
            new, resources = search.admission(32, 16)
        self.assertEqual(new, 0)
        self.assertEqual(resources["memory_probe_error"], "unavailable")

    def test_checkpoint_config_can_change_live_without_changing_solver_threads(self):
        with TemporaryDirectory() as temporary:
            settings = Path(temporary) / "worker-resources.json"
            self.assertEqual(search.worker_target(settings, 16, 1), (16, None))
            settings.write_text('{"workers":32,"solver_threads":1}', encoding="utf-8")
            self.assertEqual(search.worker_target(settings, 16, 1), (32, None))
            settings.write_text('{"workers":25,"solver_threads":2}', encoding="utf-8")
            workers, note = search.worker_target(settings, 32, 1)
            self.assertEqual(workers, 32)
            self.assertIn("drained restart", note)
            workers, note = search.worker_target(settings, 16, 2)
            self.assertEqual(workers, 16)
            self.assertIn("invalid", note)
            settings.write_text('{"workers":40,"solver_threads":1}', encoding="utf-8")
            self.assertEqual(search.worker_target(settings, 32, 1), (40, None))

    def test_performance_selection_respects_process_affinity_and_processor_groups(self):
        def record(index, efficiency, group=0):
            raw = bytearray(32)
            struct.pack_into("<II", raw, 0, 32, 0)
            struct.pack_into("<HB", raw, 12, group, index)
            raw[18] = efficiency
            return raw

        records = record(0, 1) + record(1, 1) + record(2, 0)
        self.assertEqual(search.performance_cpu_mask(records, 0b111), 0b011)
        self.assertEqual(search.performance_cpu_mask(records, 0b110), 0b010)
        self.assertEqual(search.performance_cpu_mask(records, 0b100), 0b100)
        self.assertEqual(search.performance_cpu_mask(records + record(0, 1, group=1), 0b111), 0b111)
        with self.assertRaises(ValueError):
            search.performance_cpu_mask(records[:-1], 0b111)

    def test_alternating_primary_stays_deterministic_for_paired_reviews(self):
        self.assertEqual([search.primary_model(batch) for batch in (1, 5, 9, 13)],
                         ["standard", "abliterated", "standard", "abliterated"])

    def test_training_replay_hot_reload_needs_verified_completion(self):
        baseline = {"candidate_id": "section-11"}
        with TemporaryDirectory() as temporary:
            receipt = Path(temporary) / "summary.json"
            with patch.object(search, "TRAINING_REPLAY", receipt):
                self.assertEqual(search.refresh_training_baseline(baseline, {}, None), (None, None))
                receipt.write_text('{"phase":"running"}', encoding="utf-8")
                with patch.object(search, "complete_training_replay") as verify:
                    match, signature = search.refresh_training_baseline(baseline, {}, None)
                    self.assertEqual(match["candidate_id"], "section-11")
                    self.assertEqual(match["exhaustive_training_replay"]["status"], "running")
                    verify.assert_not_called()
                    self.assertEqual(search.refresh_training_baseline(baseline, {}, signature), (None, signature))
                receipt.write_text('{"phase":"complete"}', encoding="utf-8")
                with patch.object(search, "complete_training_replay", side_effect=ValueError("different solver")):
                    match, signature = search.refresh_training_baseline(baseline, {}, signature)
                    self.assertEqual(match["candidate_id"], "section-11")
                    self.assertEqual(match["exhaustive_training_replay"]["status"], "unverified")
                receipt.write_text('{"phase":"complete","verified":true}', encoding="utf-8")
                with patch.object(search, "complete_training_replay", return_value={"candidate_id": "new"}) as verify:
                    match, _ = search.refresh_training_baseline(baseline, {}, signature)
                    self.assertEqual(match["candidate_id"], "new")
                    verify.assert_called_once()


if __name__ == "__main__":
    unittest.main()
