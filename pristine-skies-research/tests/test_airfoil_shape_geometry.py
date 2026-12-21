from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from integrations import airfoil_shape_geometry as shape
from integrations import vspaero_airfoil_study as study


class AirfoilShapeGeometryTests(unittest.TestCase):
    def setUp(self):
        self.base = np.stack((.1 * np.sqrt(study.X) * (1 - .9 * study.X), - .06 * np.sqrt(study.X)))
        self.legacy = study.perturb(self.base, .0045, .0075, study.THIN)

    def test_old_controls_preserve_geometry_exactly_with_zero_new_offsets(self):
        np.testing.assert_array_equal(shape.proposal(self.base, (.0045, .0075, 0, 0)), self.legacy)

    def test_new_controls_are_independent_and_keep_endpoints_and_thickness(self):
        profiles = [shape.proposal(self.base, controls) for controls in (
            (.0045, .0075, .002, 0), (.0045, .0075, 0, .002), (.0045, .0075, .002, -.002))]
        changes = np.array([(profile - self.legacy).mean(axis=0) for profile in profiles])
        self.assertEqual(np.linalg.matrix_rank(changes[:2]), 2)
        self.assertGreaterEqual(changes[0].min(), 0)
        self.assertLess(changes[1].min(), 0)
        self.assertGreater(changes[1].max(), 0)
        np.testing.assert_allclose(changes[2], changes[0] - changes[1], rtol=0, atol=1e-14)
        self.assertLessEqual(np.max(np.abs(changes[2])), .004 + 1e-14)
        for profile in profiles:
            np.testing.assert_array_equal(profile[:, [0, -1]], self.legacy[:, [0, -1]])
            np.testing.assert_allclose(profile[0] - profile[1], self.base[0] - self.base[1], rtol=0, atol=1e-14)

    def test_invalid_controls_and_malformed_geometry_are_rejected(self):
        for controls in ((.01, 0), (0, 0, .0021, 0), (0, 0, np.nan, 0), (0, 0, 0, np.inf)):
            with self.subTest(controls=controls), self.assertRaises(ValueError):
                shape.proposal(self.base, controls)
        for section in (self.base[:, :-1], self.base[::-1], self.base * np.nan):
            with self.assertRaises(ValueError):
                shape.proposal(section, (0, 0, .001, 0))

    def test_native_evaluation_solves_each_lift_using_existing_matching_logic(self):
        cohort = replace(study.THIN, directory=Path("isolated"))
        controls = (.0045, .0075, .002, -.002)
        ref, lineage = {"reference": "native"}, {"solver": "native"}
        observed_angles = []

        def native_cases(folder, section, angles, runtime_ref, runtime_cohort, hashes, timeout, *, solver_threads):
            self.assertEqual(folder, cohort.directory / "shape-smoke")
            self.assertEqual((runtime_ref, runtime_cohort, hashes, timeout, solver_threads),
                             (ref, cohort, lineage, 240, 1))
            np.testing.assert_array_equal(section, shape.proposal(self.base, controls))
            observed_angles.append(angles)
            return {"status": "accepted", "id": str(angles), "path": str(folder), "rows": [
                {"outputs": [.20 + .1 * alpha, .004, -.04], "actual_alpha_deg": alpha}
                for alpha in angles
            ]}

        with patch.object(shape.native, "native_cases", side_effect=native_cases):
            result = shape.evaluate("shape-smoke", controls, self.base, ref, cohort, lineage)
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["offsets"], list(controls))
        self.assertEqual(observed_angles, [study.ANGLES, (1.,), (1.5,), (2.,)])
        self.assertEqual([point["target_cl"] for point in result["points"]], list(shape.native.TARGETS))

    def test_failed_native_sweep_keeps_receipt_and_never_reports_a_match(self):
        cohort = replace(study.THIN, directory=Path("isolated"))
        with patch.object(shape.native, "native_cases", return_value={
            "status": "failed", "path": "failed-sweep", "error": "native output missing",
        }) as solve:
            result = shape.evaluate("shape-smoke", (0, 0, .001, 0), self.base, {}, cohort, {})
            solve.assert_called_once()
        self.assertEqual(result["status"], "native_failed")
        self.assertEqual(result["points"], [])
        self.assertEqual(result["sweep"], "failed-sweep")
        self.assertEqual(result["error"], "native output missing")


if __name__ == "__main__":
    unittest.main()

