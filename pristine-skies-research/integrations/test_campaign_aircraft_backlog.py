"""Safety and retention checks for committed archive selection."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ps.core import digest, identity, save
from . import campaign_aircraft_backlog as backlog
from . import qwen_review


def write_case(directory, experiment, family="B00", fidelity="native", status="completed", calls=1, tampered=False):
    config = {"experiment": experiment}
    run_id = identity(config)
    result = {
        "evaluation_id": run_id,
        "inputs": {**config, "edited_after_commit": True} if tampered else config,
        "family": family,
        "design_id": family + "-example",
        "fidelity": fidelity,
        "solver_calls": calls,
        "status": "Completed study",
        "verified_feasible": False,
        "aero": {
            "status": "Unverified", "mesh": [7, 17],
            "flight": {"mach": .78, "altitude_m": 10668},
            "points": [{"status": status, "history_accepted": False, "cl": None,
                        "error": "History output invalid in C:/test/path/result.log"}],
        },
    }
    path = directory / run_id[:20] / "result.json"
    save(path, result)
    return run_id, path


class AircraftBacklog(unittest.TestCase):
    def test_native_digest_and_identity_leave_archives_read_only(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            failed, failed_path = write_case(directory, "broken-native", family="B03", status="native_failure")
            valid, valid_path = write_case(directory, "native")
            write_case(directory, "tampered", tampered=True)
            write_case(directory, "zero-calls", calls=0)
            write_case(directory, "only-geometry", fidelity="screen")
            before = {str(file): digest(file) for file in directory.glob("*/result.json")}
            with (patch.object(qwen_review, "EVALUATIONS", directory),
                  patch.object(qwen_review, "chat", side_effect=AssertionError("Archive selector called Qwen"))):
                cases = backlog.iter_archived_cases()
                self.assertEqual(backlog.iter_archived_cases(1), cases[:1])
            self.assertEqual([row["run_id"] for row in cases], [failed, valid])
            self.assertEqual([row["artifact_sha256"] for row in cases], [digest(failed_path), digest(valid_path)])
            self.assertEqual(cases[0]["facts"]["solver_status"], "native_failure")
            self.assertEqual(cases[0]["facts"]["flight_mach"], .78)
            self.assertIsNone(cases[0]["facts"]["selected_point_cl"])
            self.assertNotIn("C:/test", json.dumps(cases))
            self.assertEqual(before, {str(file): digest(file) for file in directory.glob("*/result.json")})

    def test_equivalent_diagnostics_collapse_and_families_are_diverse(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            write_case(directory, "b00-history-v1")
            write_case(directory, "b00-history-v2")
            write_case(directory, "b01-history", family="B01")
            with patch.object(qwen_review, "EVALUATIONS", directory):
                cases = backlog.iter_archived_cases()
            self.assertCountEqual([row["facts"]["family"] for row in cases], ["B00", "B01"])
            self.assertTrue(all(len(json.dumps(row["facts"]).encode()) <= 1536 for row in cases))


if __name__ == "__main__":
    unittest.main()
