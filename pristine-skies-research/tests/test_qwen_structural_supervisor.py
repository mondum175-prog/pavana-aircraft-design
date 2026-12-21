import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from qwen_rl import structural_supervisor as supervisor


class StructuralStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name).resolve()
        self.options = SimpleNamespace(work_dir=self.work)
        self.checkpoint = {"working_adapter": None, "champion_adapter": None}

    def write_round(self, number, promote=False):
        output = self.work / "runs" / f"round-{number:06d}"
        adapter = output / "adapter"
        adapter.mkdir(parents=True)
        (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
        (adapter / "adapter_model.safetensors").write_bytes(b"weights")
        (adapter / "optimizer.pt").write_bytes(b"optimizer")
        (adapter / "README.md").write_text("Keep this metadata.", encoding="utf-8")
        supervisor.safe_save(output / "run_report.json", {
            "adapter_path": str(adapter), "training_verified": True, "promote": promote, "accepted": promote,
        })
        self.checkpoint["pending"] = {"number": number, "output": str(output)}
        return adapter

    def complete_round(self, number, promote=False):
        adapter = self.write_round(number, promote)
        supervisor.finalize_round(self.options, self.checkpoint, "completed", 0)
        return adapter

    def test_keep_champion_and_three_latest_and_preserve_reports(self):
        first = self.complete_round(0, promote=True)
        later = [self.complete_round(number) for number in range(1, 5)]
        self.assertTrue((first / "adapter_model.safetensors").is_file())
        self.assertFalse((later[0] / "adapter_model.safetensors").exists())
        self.assertTrue(all((adapter / "optimizer.pt").is_file() for adapter in later[1:]))
        latest = self.complete_round(5, promote=True)
        for adapter in (first, *later[:2]):
            self.assertFalse((adapter / "adapter_model.safetensors").exists())
            self.assertFalse((adapter / "optimizer.pt").exists())
            self.assertTrue((adapter / "adapter_config.json").is_file())
            self.assertTrue((adapter / "README.md").is_file())
            self.assertTrue((adapter.parent / "run_report.json").is_file())
            self.assertTrue((self.work / "receipts" / (adapter.parent.name + ".json")).is_file())
        self.assertEqual(self.checkpoint["recent_verified_adapters"], [str(latest), str(later[3]), str(later[2])])

    def test_retire_only_after_durable_checkpoint_and_retry_locked_files(self):
        old = self.complete_round(0)
        self.complete_round(1)
        self.complete_round(2)
        self.write_round(3)
        real_unlink = Path.unlink
        target = old / "adapter_model.safetensors"

        def locked_unlink(path, *args, **kwargs):
            if path == target:
                state = json.loads((self.work / "checkpoint.json").read_text(encoding="utf-8"))
                self.assertEqual(state["last_round"]["number"], 3)
                self.assertIn(str(old), state["adapter_retirement_queue"])
                self.assertTrue((self.work / "receipts" / "round-000003.json").is_file())
                raise PermissionError("Simulated file being read")
            return real_unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", locked_unlink):
            supervisor.finalize_round(self.options, self.checkpoint, "completed", 0)
        self.assertTrue(target.is_file())
        self.assertEqual(self.checkpoint["adapter_retirement_queue"], [str(old)])
        supervisor.retire_old_adapters(self.work, self.checkpoint)
        self.assertFalse(target.exists())
        self.assertEqual(self.checkpoint["adapter_retirement_queue"], [])

    def test_leave_unowned_files_untouched(self):
        outside = self.work / "user-files" / "round-000000" / "adapter"
        outside.mkdir(parents=True)
        inside = self.write_round(2)
        (outside / "optimizer.pt").write_bytes(b"user data")
        self.checkpoint["adapter_retirement_queue"] = [str(outside), str(inside)]
        supervisor.retire_old_adapters(self.work, self.checkpoint)
        self.assertTrue((outside / "optimizer.pt").is_file())
        self.assertTrue((inside / "optimizer.pt").is_file())

    def test_migration_reads_existing_verified_receipts(self):
        old = []
        for number in range(5):
            adapter = self.write_round(number)
            supervisor.safe_save(self.work / "receipts" / f"round-{number:06d}.json", {
                "number": number, "candidate_adapter": str(adapter), "output": str(adapter.parent),
                "training_verified": True, "result": "trained",
            })
            old.append(adapter)
        self.checkpoint["champion_adapter"] = str(old[0])
        self.checkpoint["working_adapter"] = str(old[4])
        supervisor.initialize_adapter_history(self.work, self.checkpoint)
        self.assertEqual(self.checkpoint["recent_verified_adapters"], list(map(str, reversed(old[2:]))))
        self.assertEqual(self.checkpoint["adapter_retirement_queue"], [str(old[1])])
        supervisor.retire_old_adapters(self.work, self.checkpoint)
        self.assertTrue((old[0] / "optimizer.pt").is_file())
        self.assertFalse((old[1] / "optimizer.pt").exists())

    @unittest.skipUnless(os.name == "nt", "Windows scheduler admission")
    def test_disk_floor_checks_before_launching_round(self):
        model = self.work / "model"
        model.mkdir()
        (model / "config.json").write_text("{}", encoding="utf-8")
        options = SimpleNamespace(
            work_dir=self.work / "supervisor", data_root=self.work, model=model, steps=48, round_timeout=1200,
            cooldown=60, ram_limit_gib=48, max_start_gpu_gib=7, min_free_disk_gib=2, gpu=0,
        )
        telemetry = {"ram_used_gib": 25., "gpu_total_mib": 12282, "gpu_used_mib": 1300}
        with (
            patch.object(supervisor, "control", side_effect=["run", "stop"]),
            patch.object(supervisor, "resources", return_value=telemetry),
            patch.object(supervisor, "free_disk_gib", return_value=1.5),
            patch.object(supervisor, "write_status", wraps=supervisor.write_status) as statuses,
            patch.object(supervisor, "run_round") as run_round,
            patch.object(supervisor.time, "sleep"),
        ):
            self.assertEqual(supervisor.supervise(options), 0)
        run_round.assert_not_called()
        waiting = statuses.call_args_list[0]
        self.assertEqual(waiting.args[2], "waiting_resources")
        self.assertEqual(waiting.kwargs["resources"]["disk_free_gib"], 1.5)


if __name__ == "__main__":
    unittest.main()
