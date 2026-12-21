import json
import unittest

import numpy as np

from integrations.auxiliary_drag import MAX_FIT_ROWS, fit_drag, load_drag, sample_drag


class AuxiliaryDragTests(unittest.TestCase):
    def test_model_retrains_and_round_trips_grouped_calibration(self):
        rng = np.random.default_rng(54)
        x = rng.uniform(-1, 1, (600, 3))
        y = .99 + .08 * (x[:, 0] - .3)**2 + .02 * x[:, 1] * x[:, 2]
        model = fit_drag(x, y)
        reloaded = load_drag(json.loads(json.dumps(model.as_dict(), allow_nan=False)))
        self.assertEqual(model.observed_rows, 600)
        self.assertEqual(model.trained_rows, MAX_FIT_ROWS)
        self.assertGreater(model.holdout_rows, 0)
        self.assertLess(model.holdout_rmse, .01)
        np.testing.assert_array_equal(model.predict(x[:12]), reloaded.predict(x[:12]))
        self.assertIsInstance(reloaded.predict(x[0]), float)

    def test_quantizes_without_repeating_measured_or_queued_designs(self):
        x = np.array([[-1., -1.], [0., 0.], [1., 1.], [0., -.5]])
        y = np.array([1.2, .96, 1.1, .99])
        spacing = np.array([.10, .25])
        seen = [[.2, 0], [0, .25]]
        args = dict(seen=seen, count=17, seed=919, quantum=spacing, anchor=[1.0, -.25])
        first = sample_drag(x, y, **args)
        second = sample_drag(x, y, **args)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (17, 2))
        self.assertTrue((np.abs(first) <= 1).all())
        lattice = np.rint(first / spacing).astype(int)
        np.testing.assert_allclose(first, lattice * spacing)
        known = set(map(tuple, np.rint(np.vstack([x, seen]) / spacing).astype(int)))
        self.assertFalse(known & set(map(tuple, lattice)))
        self.assertEqual(len(set(map(tuple, lattice))), len(first))

    def test_cold_start_and_nearly_exhausted_lattice(self):
        out = sample_drag([], [], seen={(0,), (-1,)}, count=8, seed=52, quantum=[1.0], anchor=[-.8])
        np.testing.assert_array_equal(out, [[1.]])
        fitted = fit_drag(np.array([[0.]]), [-.003])
        self.assertAlmostEqual(fitted.predict([.33]), -.003)

    def test_prior_is_locally_corrected_with_observed_residuals(self):
        x = np.linspace(-1, 1, 21).reshape(-1, 1)
        prior = fit_drag(x, 1.0 + (x[:, 0] + .65)**2)
        observed = 1.0 + (x[:, 0] - .65)**2
        out = sample_drag(x, observed, seen=[], count=10, seed=13, quantum=.01, prior=prior)
        self.assertTrue(np.mean(out[:4, 0]) > .35)
        self.assertTrue(np.any(out < -.15))

    def test_rejects_nonfinite_measured_data_and_invalid_model(self):
        with self.assertRaises(ValueError):
            fit_drag([[0.]], [float('nan')])
        payload = fit_drag([[0.]], [.01]).as_dict()
        payload['coefficients'][0] = float('inf')
        with self.assertRaises(ValueError):
            load_drag(payload)


if __name__ == "__main__":
    unittest.main()
