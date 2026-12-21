from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from integrations import vspaero_airfoil_study as study


class NativeHistoryAngleTests(unittest.TestCase):
    def test_history_matches_installed_angle_across_decimal_rounding_boundary(self):
        installed_angle = 2.7506023749999997
        observed_angle = 2.750602375
        self.assertNotEqual(round(installed_angle, 8), round(observed_angle, 8))
        outputs = dict(zip(study.OUTPUT_KEYS, (0.4, 0.007, -0.06), strict=True))
        row = {"AoA": observed_angle, "Mach": 0.78, "Re/1e6": 37.08670729, **outputs}
        runner = SimpleNamespace(
            history=lambda path: [row],
            screen=lambda history: {"checks": {"drag_history": True}},
        )
        reference = {"MachStart": 0.78, "ReCref": 37086707.29}
        with patch.dict(sys.modules, {"runner": runner}), patch.object(study, "polar_rows", return_value=[row]):
            result, = study.labels(Path("unused"), reference, angles=(installed_angle,))
            self.assertTrue(result["accepted"])
            self.assertEqual(result["conditions"][1], installed_angle)
            with self.assertRaises(ValueError):
                study.labels(Path("unused"), reference, angles=(installed_angle + 1e-6,))


if __name__ == "__main__":
    unittest.main()
