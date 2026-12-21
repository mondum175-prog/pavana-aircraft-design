import io
import unittest

import numpy as np

from integrations.flow_rom import FlowROM, SCHEMA, fit_rom


class FlowROMTests(unittest.TestCase):
    def test_quadratic_manifold_recovers_curvature_outside_pod_span(self):
        train = np.linspace(-1., 1., 25)[:, None]
        test = np.linspace(-.95, .95, 12)[:, None]

        def states(x):
            return np.column_stack((x[:, 0], .6 * x[:, 0] ** 2))

        labels = 2 + .2 * train
        linear = fit_rom(train, states(train), labels, rank=1, nonlinear=False)
        nonlinear = fit_rom(train, states(train), labels, rank=1)
        simple, simple_qoi = linear.predict(test)
        curved, curved_qoi = nonlinear.predict(test)
        self.assertEqual(nonlinear.rank, 1)
        self.assertTrue(nonlinear.nonlinear)
        self.assertFalse(linear.nonlinear)
        self.assertLess(np.linalg.norm(curved - states(test)), .12 * np.linalg.norm(simple - states(test)))
        np.testing.assert_allclose(curved_qoi, simple_qoi)
        np.testing.assert_allclose(curved_qoi, 2 + .2 * test, atol=.003)

    def test_archived_coefficients_reproduce_output_without_pickle(self):
        x = np.linspace(-1, 1, 14)[:, None]
        model = fit_rom(x, np.column_stack((x[:, 0], x[:, 0] ** 3)), rank=1)
        file = io.BytesIO()
        np.savez(file, **model.as_arrays())
        file.seek(0)
        with np.load(file, allow_pickle=False) as saved:
            self.assertEqual(saved["schema"].item(), SCHEMA)
            restored = FlowROM(**{name: saved[name] for name in saved.files if name != "schema"})
        expected, _ = model.predict(np.array([.2]))
        estimate, missing = restored.predict(np.array([.2]))
        np.testing.assert_array_equal(estimate, expected)
        self.assertIsNone(missing)

    def test_flat_fields_need_no_modes(self):
        x = np.zeros((3, 2))
        model = fit_rom(x, np.ones((3, 4)))
        predicted, missing = model.predict(x)
        self.assertEqual(model.rank, 0)
        np.testing.assert_array_equal(predicted, np.ones((3, 4)))
        self.assertIsNone(missing)

    def test_rejects_misaligned_measurements(self):
        with self.assertRaises(ValueError):
            fit_rom(np.ones((3, 2)), np.ones((3, 4)), qoi=np.ones((2, 1)))


if __name__ == "__main__":
    unittest.main()
