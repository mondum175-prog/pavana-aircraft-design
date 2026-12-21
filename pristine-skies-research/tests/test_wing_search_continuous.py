import json
from pathlib import Path
import tempfile
import unittest

from integrations.wing_search_continuous import connect, decoded, plateau, quantize, select_trial
from integrations.wing_search_reference import matched_training_baseline, training_drag_comparison


class ContinuousWingSearchTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.db = connect(Path(self.directory.name) / "search.sqlite3")
        self.addCleanup(self.db.close)

    def complete(self, number, score):
        self.db.execute(
            "INSERT INTO queue(candidate_key,offsets,origin,state,max_ratio,mean_ratio,updated_utc) "
            "VALUES(?,?,?,?,?,?,?)",
            (str(number), json.dumps([0.] * 6), "fixture", "matched" if score is not None else "rejected",
             score, score, "2026-01-01T00:00:00+00:00"),
        )

    def test_no_progress_reports_plateau_after_full_window(self):
        for number in range(24):
            self.complete(number, .99)
        self.assertEqual(plateau(self.db, 24, 12), (True, "matched_drag_improvement_stalled"))
        self.assertEqual(plateau(self.db, 24, 24), (False, None))

    def test_improvement_and_sparse_evidence_are_distinguished(self):
        for number in range(12):
            self.complete(number, 1. if number < 11 else .998)
        self.assertEqual(plateau(self.db, 12, 0), (False, None))
        for number in range(12, 24):
            self.complete(number, None)
        self.assertEqual(plateau(self.db, 24, 12), (True, "sparse_native_evidence"))

    def test_restart_replays_pending_candidate_within_bounds(self):
        seed = [0., 0., .0075, .01125, 0., 0.]
        reference = {"seed_offsets": [seed]}
        trial = select_trial(self.db, reference, None, 0, False, [])
        with self.db:
            self.db.execute("UPDATE queue SET state='running' WHERE ordinal=?", (trial["ordinal"],))
        resumed = select_trial(self.db, reference, None, 1, False, [])
        self.assertEqual(trial["candidate_key"], resumed["candidate_key"])
        self.assertEqual(decoded(quantize([1.] * 6)), [.0015, .0015, .0075, .01125, .0015, .0015])

    def test_training_baseline_is_a_single_measured_geometry(self):
        points = [
            {"target_cl": lift, "actual_cl": lift, "cdiw": drag, "case_id": str(lift), "native_receipt_sha256": "test"}
            for lift, drag in zip((.30, .35, .40), (.004, .005, .006), strict=True)
        ]
        best = {"candidate_id": "section-best", "geometry_id": "best", "offsets": [0.] * 6,
                "source": "matched.npz", "mean_cdiw": .005, "points": points}
        reference = {
            "source_archives": [{"archive": "matched.npz"}],
            "native_contract": {"lift_tolerance": 2e-5},
            "ranked": [{**best, "candidate_id": "operational", "source": "captured-operational-leader",
                        "mean_cdiw": .004}, best, {**best, "candidate_id": "other", "mean_cdiw": .006}],
        }
        baseline = matched_training_baseline(reference)
        self.assertEqual(baseline["candidate_id"], "section-best")
        self.assertEqual(baseline["ranked_geometries"], 2)
        candidate = [{**point, "cdiw": point["cdiw"] * .98} for point in points]
        comparison = training_drag_comparison(candidate, baseline)
        self.assertAlmostEqual(comparison["mean_improvement_percent"], 2.)
        self.assertTrue(comparison["improves_at_all_lift_points"])
        self.assertFalse(baseline["all_training_data_beaten"])
        candidate[0]["actual_cl"] += .001
        self.assertIsNone(training_drag_comparison(candidate, baseline))


if __name__ == "__main__":
    unittest.main()

