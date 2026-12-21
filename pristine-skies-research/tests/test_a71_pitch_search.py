import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from integrations import a71_pitch_search as search


class PitchGuidanceTests(unittest.TestCase):
    def test_restoration_probes_stay_inside_the_native_shape_bounds(self):
        bounds = np.array([1500, 1500, 7500, 11250, 1500, 1500])
        high = (0, 0, 7500, 11250, 1500, 1500)
        low = (0, 0, 4500, 2500, 250, 0)
        rows = [(high, .98, .043), (low, 1.025, .012)]
        choices = search.propose(rows, {high, low}, bounds, 4, spanwise=True)
        self.assertEqual(choices[0], ((0, 0, 4500, 1250, 250, 0), "aft_kink_pitch_recovery"))
        self.assertEqual(choices[1], ((0, 0, 0, 0, 0, 0), "neutral_pitch_reference"))
        self.assertEqual(len({key for key, _ in choices}), 4)
        for key, _ in choices:
            self.assertTrue(np.all(np.abs(key) < bounds))
            self.assertNotIn(key, {high, low})

    def test_wing_enqueues_without_marking_a_candidate_scored_or_running(self):
        with sqlite3.connect(":memory:") as db:
            db.executescript("""CREATE TABLE queue (
                ordinal INTEGER PRIMARY KEY, candidate_key TEXT UNIQUE, offsets TEXT, origin TEXT,
                state TEXT DEFAULT 'pending', updated_utc TEXT, result TEXT, comparison TEXT);
                INSERT INTO queue(candidate_key,state) VALUES ('live-trial','running');""")
            spec = search.PathSpec(None, np.array([1500] * 6), "queue", None)
            proposals = [((i, 0, 0, 0, 0, 0), "fixture") for i in range(1, 5)]
            self.assertEqual(len(search.enqueue(db, "wing", spec, proposals)), 3)
            self.assertEqual(search.enqueue(db, "wing", spec, proposals), [])
            active = list(db.execute("SELECT candidate_key FROM queue WHERE state='running'"))
            self.assertEqual(active, [("live-trial",)])
            pending = list(db.execute("SELECT result,comparison FROM queue WHERE state='pending'"))
            self.assertEqual(pending, [(None, None)] * 3)

    def test_expanded_waits_during_empty_queue_and_keeps_current_generation(self):
        with sqlite3.connect(":memory:") as db:
            db.executescript("""CREATE TABLE trials (
                fore INTEGER, aft INTEGER, mid INTEGER, reflex INTEGER, id TEXT UNIQUE,
                generation INTEGER,state TEXT, score REAL,pitch REAL,result TEXT,
                PRIMARY KEY(fore,aft,mid,reflex));
                INSERT INTO trials(fore,aft,mid,reflex,id,generation,state)
                VALUES (0,0,1,0,'live-trial',20,'running');""")
            spec = search.PathSpec(None, np.array([7500,11250,2000,2000]), "trials", "pavana-airfoil-camber-bernstein-v1")
            proposals = [((0, 0, 2, 0), "fixture")]
            self.assertEqual(search.enqueue(db, "expanded", spec, proposals), [])
            with db:
                db.execute("INSERT INTO trials(fore,aft,mid,reflex,id,generation,state) VALUES (0,0,3,0,'already-queued',20,'queued')")
            result = search.enqueue(db, "expanded", spec, proposals)
            self.assertEqual(len(result), 1)
            self.assertEqual(db.execute("SELECT generation,state,score,pitch,result FROM trials WHERE id=?",
                                        (result[0]["id"],)).fetchone(), (20,"queued",None,None,None))
            self.assertEqual(search.enqueue(db, "expanded", spec, proposals), [])

    def test_verified_goal_requires_matching_benchmark_and_independent_pass(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            receipt = root / "verified_goal.json"
            record = {"classification": "independently_replayed_simulation_benchmark_pass",
                      "passed_simulation_benchmark": True, "benchmark_version": "simulation-1.0.0",
                      "benchmark_sha256": "b" * 64, "candidate_sha256": "c" * 64, "job_id": "MK-II-A-0000001"}
            receipt.write_text(json.dumps({"independent_benchmark_evidence": record}), encoding="utf-8")
            (root / "status.json").write_text(json.dumps({"state": "goal_met", "verified_goal_receipt": str(receipt)}),
                                              encoding="utf-8")
            with patch.object(search, "MASTER", root):
                self.assertTrue(search.verified_goal("b" * 64))
                with self.assertRaises(RuntimeError):
                    search.verified_goal("a" * 64)


if __name__ == "__main__":
    unittest.main()
