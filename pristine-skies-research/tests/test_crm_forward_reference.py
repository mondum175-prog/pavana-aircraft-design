import unittest

from integrations import crm_forward_reference as crm


class CrmForwardReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points = crm.load_points()
        cls.splits = crm.split_points(cls.points)

    def test_runs_and_cells_do_not_cross_partitions(self):
        seen_runs = set()
        seen_cells = set()
        for points in self.splits.values():
            runs = {p.run for p in points}
            cells = {p.group for p in points}
            self.assertFalse(seen_runs & runs)
            self.assertFalse(seen_cells & cells)
            seen_runs.update(runs)
            seen_cells.update(cells)
        self.assertEqual(len(seen_runs), 97)
        self.assertEqual(len(seen_cells), 42)

    def test_repeat_sweeps_and_dynamic_pressure_variants_stay_together(self):
        known_related_sweeps = {103, 108, 209}
        cells = {p.group for p in self.points if p.run in known_related_sweeps}
        self.assertEqual(len(cells), 1)

    def test_query_abstains_for_non_crm_and_out_of_box(self):
        arbitrary = crm.reference_query(crm.OUTPUT, {"model": "A-71", "test": 197}, crm.METHODS[0])
        self.assertEqual(arbitrary["status"], "abstained")
        self.assertNotIn("coefficients", arbitrary)
        request = {
            "model": "NASA Common Research Model",
            "test": 197,
            "configuration": {"name": "wing_body", "tail_incidence_deg": None,
                              "transition_strips_present": True},
            "conditions": dict(zip(crm.CONDITION_FIELDS, (0, 0.15, 5, 1390), strict=True)),
        }
        outside = crm.reference_query(crm.OUTPUT, request, crm.METHODS[0])
        self.assertEqual(outside["status"], "abstained")
        self.assertNotIn("coefficients", outside)

    def test_reference_api_restores_weights_for_training_range_point(self):
        point = self.splits["train"][0]
        request = {
            "model": "NASA Common Research Model",
            "test": 197,
            "configuration": dict(zip(("name", "tail_incidence_deg", "transition_strips_present"),
                                      point.configuration, strict=True)),
            "conditions": dict(zip(crm.CONDITION_FIELDS, point.conditions, strict=True)),
        }
        result = crm.reference_query(crm.OUTPUT, request, crm.METHODS[0])
        self.assertEqual(result["status"], "estimated_in_marginal_range")
        self.assertFalse(result["optimizer_eligible"])
        self.assertGreater(result["coefficients"]["cd_twics"], 0)


if __name__ == "__main__":
    unittest.main()
