"""Offline unit tests (no solver). Run: python -B -m unittest discover -s tests -p "test_*.py" """
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pavana_ml import safeio
from pavana_ml.search import Plateau, Quadratic, latin_hypercube, surrogate_picks


class SafeIo(unittest.TestCase):
    def test_round_trip_and_no_leftovers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "status.json"
            for i in range(20):
                self.assertTrue(safeio.save_json(path, {"i": i}))
            self.assertEqual(safeio.load_json(path), {"i": 19})
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["status.json"])

    def test_survives_reader_holding_file(self):
        # Reproduces the WinError 5 crash: a reader holds the file while the writer replaces it.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "status.json"
            safeio.save_json(path, {"i": 0})
            stop = threading.Event()

            def reader():
                while not stop.is_set():
                    try:
                        with path.open("rb") as handle:
                            handle.read()
                    except OSError:
                        pass

            thread = threading.Thread(target=reader)
            thread.start()
            try:
                for i in range(200):
                    safeio.save_json(path, {"i": i}, required=False)
            finally:
                stop.set()
                thread.join()
            json.loads(path.read_text(encoding="utf-8"))


class Search(unittest.TestCase):
    def test_quadratic_recovers_minimum(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(-1, 1, (80, 3))
        target = np.array([0.2, -0.3, 0.1])
        y = 1 + ((x - target) ** 2).sum(axis=1) + 0.3 * (x[:, 0] - 0.2) * (x[:, 1] + 0.3)
        model = Quadratic().fit(x, y)
        self.assertLess(np.max(np.abs(model.predict(x) - y)), 1e-6)
        picks = surrogate_picks(x, y, 4, rng, seen=set(), quantum=1e-3, repair=lambda p: p)
        self.assertEqual(len(picks), 4)
        self.assertLess(np.linalg.norm(picks[0] - target), 0.05)

    def test_latin_hypercube_covers_each_dimension(self):
        points = latin_hypercube(16, 3, np.random.default_rng(1))
        self.assertEqual(points.shape, (16, 3))
        for d in range(3):
            self.assertEqual(len(set(np.floor((points[:, d] + 1) * 8).astype(int))), 16)

    def test_plateau(self):
        plateau = Plateau(patience=3, tolerance=1e-4, minimum_generations=3)
        for value in (1.0, 0.9, 0.8, 0.79):
            self.assertFalse(plateau.update(value))
        for value in (0.79, 0.79):
            plateau.update(value)
        self.assertTrue(plateau.update(0.78995))


if __name__ == "__main__":
    unittest.main()
