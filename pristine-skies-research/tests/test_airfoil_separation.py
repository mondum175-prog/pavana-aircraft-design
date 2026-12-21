from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from integrations.airfoil_separation import measure, su2_section


class DirectionalSeparationTests(unittest.TestCase):
    def test_area_weighted_forward_reverse_crossflow(self):
        report = measure([[0, 1, 0]] * 3, [[3, 0, 0], [-2, 0, 0], [0, 0, 2]], [2, 3, 5], [1, 1, 0])
        self.assertEqual(report["face_count"], 3)
        self.assertAlmostEqual(report["area_weighted_indicator"], .55)

    def test_swept_tangent_and_zero_velocity(self):
        report = measure([[0, 1, 0]], [[0, 0, 3]], [1], [1, 0, 0], 90)
        self.assertAlmostEqual(report["area_weighted_indicator"], 0)
        with self.assertRaisesRegex(ValueError, "First fluid-cell velocity"):
            measure([[0, 1, 0]], [[0, 0, 0]], [1], [1, 0, 0])

    def test_su2_first_fluid_cell_and_mesh_binding(self):
        with TemporaryDirectory() as stage:
            mesh = Path(stage) / "mesh.su2"
            restart = Path(stage) / "restart.csv"
            mesh.write_text("NDIME= 2\nNPOIN= 3\n0 0 0 0\n1 0 0 1\n0 1 0 2\n"
                            "NELEM= 1\n5 0 1 2\nNMARK= 1\nMARKER_TAG= AIRFOIL\nMARKER_ELEMS= 1\n3 0 1\n")
            header = '"PointID","x","y","Density","Momentum_x","Momentum_y"\n'
            restart.write_text(header + "2,0,1,2,-2,0\n0,0,0,1,0,0\n1,1,0,1,0,0\n")
            report = su2_section(mesh, restart, "AIRFOIL", [1, 0, 0], "upper")
            self.assertAlmostEqual(report["area_weighted_indicator"], 1)
            restart.write_text(header + "2,0,1.1,2,-2,0\n0,0,0,1,0,0\n1,1,0,1,0,0\n")
            with self.assertRaisesRegex(ValueError, "point coordinates"):
                su2_section(mesh, restart, "AIRFOIL", [1, 0, 0], "upper")


if __name__ == "__main__":
    unittest.main()
