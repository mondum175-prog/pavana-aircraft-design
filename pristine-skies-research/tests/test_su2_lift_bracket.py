import unittest

from integrations.su2_lift_bracket import next_angle


class FixedLiftBracketTests(unittest.TestCase):
    def choose(self, samples, tried=(), **settings):
        options = {"target_cl": .50, "angle_bounds": (-4., 6.), "start_angle": 2.}
        options.update(settings)
        return next_angle(samples, tried, **options)

    def test_secant_uses_narrowest_sign_changing_interval(self):
        samples = {-2.: .10, 1.: .70, 2.: .40, 2.5: .60, 4.: .70}
        self.assertAlmostEqual(self.choose(samples), 2.25)

    def test_near_endpoint_secant_falls_back_to_bisection(self):
        self.assertEqual(self.choose({0.: .499, 2.: .80}), 1.)

    def test_local_secant_can_polish_a_near_target_match(self):
        self.assertAlmostEqual(self.choose({0.: .4998, .1: .52}), .0009900990099009)

    def test_small_move_from_converged_sample_in_narrow_angle_bracket(self):
        self.assertAlmostEqual(self.choose({-.2: .455, 0.: .50035}), -.00154355016538)


    def test_failed_secant_and_midpoint_cannot_be_reused(self):
        samples = {1.: .40, 3.: .60}
        self.assertEqual(self.choose(samples, (1.5, 2., 2.5)), 1.25)
        self.assertEqual(self.choose(samples, (2.00000001,)), 1.500000005)

    def test_converged_sample_within_lift_tolerance_stops(self):
        self.assertIsNone(self.choose({2.: .50009}))

    def test_bounds_and_finite_settings_are_enforced(self):
        self.assertEqual(self.choose({}, angle_bounds=(0., 1.)), 1.)
        self.assertEqual(self.choose({}, (1.,), angle_bounds=(0., 1.)), .5)
        with self.assertRaises(ValueError):
            self.choose({}, angle_bounds=(1., 1.))
        with self.assertRaises(ValueError):
            self.choose({}, target_cl=float("nan"))

    def test_unbracketed_secant_can_follow_a_negative_lift_slope(self):
        samples = {2.: .4, 3.: .3}
        self.assertAlmostEqual(self.choose(samples), 1.)

    def test_no_converged_samples_can_exhaust_the_bounded_probe_set(self):
        tried = []
        for expected in (0., .5, -.5, 1., -1.):
            alpha = self.choose({}, tried, angle_bounds=(-1., 1.), start_angle=0.)
            self.assertEqual(alpha, expected)
            tried.append(alpha)
        self.assertIsNone(self.choose({}, tried, angle_bounds=(-1., 1.), start_angle=0.))

    def test_out_of_bounds_or_nonfinite_observations_cannot_close_search(self):
        self.assertEqual(self.choose({7.: .50, 1.: float("nan")}), 2.)


if __name__ == "__main__":
    unittest.main()
