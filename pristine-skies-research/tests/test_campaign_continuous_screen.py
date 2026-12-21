"""Check bounded and repeatable geometry inputs for continuous advisory cycles."""

from collections import Counter
import json
import unittest
from unittest.mock import patch

from integrations import campaign_continuous_screen as continuous
from integrations import campaign_geometry
from ps.core import digest
from ps.geometry import schema


class ContinuousGeometryScreenTests(unittest.TestCase):
    def setUp(self):
        self.benchmark = digest(continuous.BENCHMARK)

    def test_existing_reference_identity_and_deltas(self):
        parent = continuous.screen_iteration(0, self.benchmark)
        original = campaign_geometry.variant_rows(42, self.benchmark)[0]
        self.assertEqual(parent["candidate_id"], original["candidate_id"])
        self.assertIsNone(parent["parent_id"])
        self.assertEqual(parent["facts"]["nominal_span_change_m"], 0.0)
        candidate = continuous.screen_iteration(1, self.benchmark)
        self.assertEqual(candidate["parent_id"], parent["candidate_id"])
        self.assertNotEqual(candidate["candidate_id"], parent["candidate_id"])
        self.assertAlmostEqual(candidate["facts"]["area_change_m2"], -17.9)

    def test_early_and_late_cycle_geometry_does_not_repeat(self):
        indices = [*range(1, 65), *range(continuous.MAX_INDEX - 63, continuous.MAX_INDEX + 1)]
        rows = [continuous.screen_iteration(i, self.benchmark) for i in indices]
        self.assertEqual(len({row["candidate_id"] for row in rows}), len(indices))
        spans = [row["inputs"]["parameters"]["span_m"] for row in rows]
        self.assertEqual(len(set(spans)), len(indices))
        self.assertEqual(Counter(int((span - 26) / 4) for span in spans[:64]), {i: 16 for i in range(4)})
        bounds = schema(continuous.FAMILY)
        for row in rows:
            self.assertTrue(all(bounds[key][0] <= value <= bounds[key][1]
                                for key, value in row["inputs"]["parameters"].items()))
        self.assertEqual(rows[-1], continuous.screen_iteration(continuous.MAX_INDEX, self.benchmark))

    def test_scope_hard_limits_and_no_native_calls(self):
        with (patch.object(campaign_geometry, "build", side_effect=AssertionError("Native CAD launched")),
              patch.object(campaign_geometry, "save", side_effect=AssertionError("Geometry data written"))):
            facts = continuous.screen_iteration(17, self.benchmark)["facts"]
        self.assertLess(len(json.dumps(facts).encode("utf-8")), 2048)
        self.assertEqual(facts["solver_calls"], 0)
        self.assertIsNone(facts["drag_coefficient"])
        self.assertIsNone(facts["burned_block_fuel_kg"])
        self.assertIsNone(facts["whole_aircraft_verified"])
        self.assertFalse(facts["optimizer_eligible"])

    def test_invalid_index_and_benchmark_fail_closed(self):
        for index in (True, -1, continuous.MAX_INDEX + 1, 1.0):
            with self.assertRaisesRegex(ValueError, "Screen index"):
                continuous.screen_iteration(index, self.benchmark)
        with self.assertRaisesRegex(ValueError, "frozen hash"):
            continuous.screen_iteration(0, "0" * 64)


if __name__ == "__main__":
    unittest.main()
