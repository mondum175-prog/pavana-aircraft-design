from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

from integrations.airfoil_shape_search import capacity, connect, plan


class ShapeSearchTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime.now(timezone.utc)
        self.config = {"workers": 32, "solver_threads": 1}
        self.live = {"updated_utc": self.now.isoformat(), "solver_threads": 1, "worker_count": 32,
                     "active": list(range(40)), "phase": "searching",
                     "matched_training_baseline": {"candidate_id": "section-11"}}

    def test_rolling_capacity_reserves_existing_and_refillable_legacy_slots(self):
        self.assertEqual(capacity(8, 0, self.live, self.config, self.now), 0)
        self.live["active"] = list(range(38))
        self.assertEqual(capacity(8, 1, self.live, self.config, self.now), 1)
        self.live["active"] = []
        self.assertEqual(capacity(8, 3, self.live, self.config, self.now), 5)

    def test_waits_for_acknowledgement_and_fresh_baseline(self):
        self.live["active"] = list(range(32))
        self.live["worker_count"] = 40
        self.assertEqual(capacity(8, 0, self.live, self.config, self.now), 0)
        self.live["worker_count"] = 32
        self.assertEqual(capacity(8, 0, self.live, self.config, self.now + timedelta(seconds=46)), 0)
        self.live["paper_benchmark"] = {"passed": True}
        self.assertEqual(capacity(8, 0, self.live, self.config, self.now), 0)

    def test_seed_identities_distinguish_new_controls_and_checkpoint_retries(self):
        legacy = {"best_drag": {"offsets": [.0075, .01125]}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "search.sqlite3"
            with closing(connect(path, {"installation": "test"})) as db:
                plan(db, 1, 8, legacy)
                rows = db.execute("SELECT fore,aft,mid,reflex,id FROM trials").fetchall()
                self.assertEqual(len(rows), 8)
                self.assertEqual(len({row["id"] for row in rows}), 8)
                self.assertEqual({(row["fore"], row["aft"]) for row in rows}, {(7500, 11250)})
                self.assertTrue(all(row["mid"] or row["reflex"] for row in rows))
                with db:
                    db.execute("UPDATE trials SET state='running' WHERE id=?", (rows[0]["id"],))
            with closing(connect(path, {"installation": "test"})) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM trials WHERE state='queued'").fetchone()[0], 8)
            with self.assertRaises(RuntimeError):
                connect(path, {"installation": "other"})


if __name__ == "__main__":
    unittest.main()
