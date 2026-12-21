from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import unittest
from unittest.mock import patch

from integrations import airfoil_viscous_research as control
from ps.core import digest


class ViscousLiftControlTests(unittest.TestCase):
    def setUp(self):
        stage = TemporaryDirectory()
        self.addCleanup(stage.cleanup)
        self.stage = Path(stage.name)
        self.target = control.COMPUTATIONAL_POINTS["cruise"]
        self.template = control.TEMPLATE.read_text(encoding="utf-8")

    def write_history(self, folder, angle, lift=.50, **first_row):
        values = {"CL": lift, "CD": .01, "CMz": -.03, "AoA": angle, "rms[Rho]": -6.}
        with (folder / "history.csv").open("w", encoding="utf-8", newline="") as history:
            writer = csv.DictWriter(history, fieldnames=list(values))
            writer.writeheader()
            writer.writerow({**values, **first_row})
            writer.writerows([values] * 19)
        (folder / "restart_flow.csv").write_text("test restart field", encoding="ascii")

    def create_fixed_probe(self, angle):
        mesh = self.stage / "airfoil.su2"
        mesh.write_bytes(b"constant test mesh")
        deck = self.stage / "case.cfg"
        control.make_deck(deck, self.template, self.target, 2, fixed_angle=angle)
        fields = control.deck_fields(deck)
        self.assertEqual(fields["FIXED_CL_MODE"], "NO")
        self.assertEqual(float(fields["AOA"]), angle)
        return digest(mesh), fields

    def test_section_11_uses_byte_identical_archived_mesh(self):
        source = self.stage / "attempt-032"
        source.mkdir()
        mesh = source / "airfoil.su2"
        mesh.write_bytes(b"archived Section-11 mesh")
        attempt = self.stage / "attempt-033"
        attempt.mkdir()
        candidate = {"section_sha256": control.SECTION11_SHA}
        with patch.object(control, "SECTION11_MESH_SHA", digest(mesh)):
            quality = control.cruise_mesh(self.stage, candidate, attempt)
            self.assertEqual(digest(attempt / "airfoil.su2"), quality["sha256"])
            self.assertEqual(mesh.read_bytes(), (attempt / "airfoil.su2").read_bytes())
            mesh.write_bytes(b"different mesh")
            with self.assertRaisesRegex(ValueError, "differs"):
                control.cruise_mesh(self.stage, candidate, attempt)

    def test_probe_rejects_a_changed_mesh_and_unheld_angle(self):
        mesh_sha, fields = self.create_fixed_probe(-.8)
        self.write_history(self.stage, -.8, AoA=-.79)
        with self.assertRaisesRegex(ValueError, "commanded fixed angle"):
            control.audited_probe(self.stage, self.target, -.8, mesh_sha, fields)

        self.write_history(self.stage, -.8)
        info = control.audited_probe(self.stage, self.target, -.8, mesh_sha, fields)
        self.assertTrue(info["matched_section_lift"])
        self.assertTrue(info["steady_screen"])
        self.assertEqual(info["alpha_deg"], -.8)

        (self.stage / "airfoil.su2").write_bytes(b"substituted mesh")
        with self.assertRaisesRegex(ValueError, "different mesh"):
            control.audited_probe(self.stage, self.target, -.8, mesh_sha, fields)

    def test_lift_match_alone_does_not_pass_drag_or_moment_stability(self):
        mesh_sha, fields = self.create_fixed_probe(-.8)
        for change in ({"CD": .011}, {"CMz": -.031}):
            with self.subTest(change=change):
                self.write_history(self.stage, -.8, **change)
                with self.assertRaisesRegex(ValueError, "unsteady"):
                    control.audited_probe(self.stage, self.target, -.8, mesh_sha, fields)

    def test_run_cruise_ignores_a_matched_but_unsteady_probe(self):
        directory = self.stage / "cruise"
        attempt = directory / "attempt-001"
        attempt.mkdir(parents=True)
        mesh = attempt / "airfoil.su2"
        mesh.write_bytes(b"same mesh through the full dispatch")
        mesh_sha = digest(mesh)
        candidate = {"candidate": "fixture", "section_sha256": "fixture-sha"}
        receipt = {"mesh_quality": {"sha256": mesh_sha}}
        controls = []

        def mock_su2(store, folder, candidate_id, point):
            fields = control.deck_fields(folder / "case.cfg")
            angle = float(fields["AOA"])
            controls.append(angle)
            self.assertEqual(digest(folder / "airfoil.su2"), mesh_sha)
            self.assertEqual(fields["FIXED_CL_MODE"], "NO")
            self.assertEqual((candidate_id, point), ("fixture", "cruise"))
            if len(controls) == 1:
                self.write_history(folder, angle, CD=.011)
            else:
                self.write_history(folder, angle, lift=.50 + .20 * (angle - 2.25))

        with patch.object(control, "run_su2", side_effect=mock_su2):
            selected, info = control.run_cruise(self.stage, directory, attempt, candidate, self.target, receipt)

        self.assertEqual(controls, [2., 2.5, 3., 2.25])
        self.assertIn("unsteady", receipt["fixed_angle_probes"][0]["blocker"])
        self.assertFalse((attempt / "probe-01-cold" / "probe.json").exists())
        self.assertTrue((selected / "probe.json").is_file())
        self.assertTrue(info["matched_section_lift"])
        self.assertEqual(info["cl"], .50)


if __name__ == "__main__":
    unittest.main()
