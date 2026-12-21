"""Regression checks for native search without an isolated-wing moment cap."""
import unittest

import numpy as np

from integrations import a71_pitch_search as search


class UncappedWingSearchTests(unittest.TestCase):
    def test_wing_pitch_does_not_affect_drag_guidance(self):
        bounds = np.array([7500, 11250, 2000, 2000])
        low_drag = (6800, 9000, 1450, -1200)
        low_pitch = (-6200, -8700, -1500, 1400)
        known = {low_drag, low_pitch}

        def propose(low_drag_pitch, low_pitch_pitch):
            observations = [(low_drag, .98, low_drag_pitch), (low_pitch, 1.025, low_pitch_pitch)]
            return search.propose(observations, known, bounds, 30, spanwise=False, pitch_limit=None)

        proposals = propose(.043, .004)
        self.assertEqual(proposals, propose(.004, .043))
        self.assertEqual(len({key for key, _ in proposals}), 30)
        self.assertEqual({reason for _, reason in proposals},
                         {"drag_search", "best_drag_refinement", "interior_exploration"})
        for key, _ in proposals:
            self.assertTrue(np.all(np.abs(key) < bounds))
            self.assertNotIn(key, known)


if __name__ == "__main__":
    unittest.main()
