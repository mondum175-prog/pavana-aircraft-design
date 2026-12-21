import unittest

import numpy as np
import torch

from integrations.wing_tandem import (
    WingPointNet,
    WingShapeBasis,
    WingTandemInverse,
    freeze_forward,
    frozen_forward_predictions,
    inverse_objective,
    validate_wing_clouds,
)
from integrations.wing_tandem_train import matched_lift_contract


def training_wings(chord_points=11):
    span = torch.linspace(0., 1., 9)[:, None]
    chord = torch.linspace(0., 1., chord_points)[None]
    coordinates = []
    for i in range(8):
        x = .15 * span + (1 - .5 * span) * chord
        y = span.expand_as(x)
        midpoint = .02 * i * chord * (1 - chord) * (1 - .5 * span)
        width = (.08 + .005 * (i % 4)) * torch.sin(torch.pi * chord).clamp_min(0) * (1 - .5 * span)
        # Mimic the distinct upper and lower x and y from a rotated section.
        upper = torch.stack((x - width * .04, y + width * .03, midpoint + width), dim=-1)
        lower = torch.stack((x + width * .04, y - width * .03, midpoint - width), dim=-1)
        coordinates.append(torch.stack((upper, lower), dim=1))
    return torch.stack(coordinates)


class WingTandemTests(unittest.TestCase):
    def test_section_calibration_uses_training_geometry_only(self):
        wings = training_wings(33)
        pointnet = WingPointNet(3, 2)
        pointnet.calibrate_geometry(wings[:6])
        self.assertTrue(torch.equal(pointnet.height_mean, wings[:6, ..., 2].mean(0)))
        self.assertTrue((pointnet.height_scale > 0).all())
        features = pointnet.encode(wings[6:])
        self.assertFalse(torch.allclose(features[0], features[1]))

    def test_requested_lift_workflow_does_not_consume_the_solved_angle(self):
        conditions = np.array([[.78, 1.5, .35], [.78, 2.5, .40]])
        targets = np.array([[.35001, .006], [.39999, .008]])
        c, c_names, y, y_names = matched_lift_contract(
            conditions, ("mach", "alpha_deg", "target_cl"), targets, ("cl", "cdiw"),
        )
        self.assertEqual(c_names, ("mach", "target_cl"))
        self.assertEqual(y_names, ("cl", "cdiw", "alpha_deg"))
        np.testing.assert_array_equal(c[:, 1], [.35, .40])
        np.testing.assert_array_equal(y[:, -1], [1.5, 2.5])

    def test_decode_preserves_template_and_surface_order(self):
        wings = training_wings()
        basis = WingShapeBasis(wings[:6], modes=8)
        restored = WingShapeBasis.from_weights(basis.state_dict())
        latents = restored.encode(wings[6:]).unsqueeze(1)
        latents = torch.cat((latents, 5 * latents), dim=1)
        decoded = restored(latents, wings[6:])
        self.assertEqual(decoded.shape, (2, 2, 9, 2, 11, 3))
        self.assertTrue(torch.equal(decoded[..., :2], wings[6:, None, ..., :2].expand_as(decoded[..., :2])))
        validate_wing_clouds(decoded.flatten(0, 1))
        self.assertTrue(torch.equal(decoded[..., 0, 0, 2], decoded[..., 1, 0, 2]))

    def test_cycle_delivers_gradient_through_fixed_surrogate(self):
        torch.manual_seed(42)
        wings = training_wings()
        basis = WingShapeBasis(wings)
        forward = WingPointNet(3, 2)
        inverse = WingTandemInverse(3, 2, basis.mode_count)
        conditions = torch.zeros(2, 3)
        targets = torch.full((2, 2), .75)
        latents = inverse(targets, conditions, basis.bounds)
        with self.assertRaisesRegex(ValueError, "freeze_forward"):
            frozen_forward_predictions(forward, basis, latents, conditions)
        original = {key: tensor.clone() for key, tensor in forward.state_dict().items()}
        freeze_forward(forward)
        predicted = frozen_forward_predictions(forward, basis, latents, conditions, wings[:2])
        self.assertEqual(predicted.shape, (2, 3, 2))
        candidates = basis(latents, wings[:2])
        for head in range(3):
            self.assertTrue(torch.allclose(predicted[:, head], forward(candidates[:, head], conditions)))
        loss = inverse_objective(predicted, targets, latents)
        loss.backward()
        self.assertTrue(any(torch.count_nonzero(p.grad) for p in inverse.parameters()))
        self.assertTrue(all(p.grad is None for p in forward.parameters()))
        self.assertTrue(all(torch.equal(original[k], v) for k, v in forward.state_dict().items()))

    def test_inequality_and_masked_columns_use_forward_output_units(self):
        predicted = torch.tensor([[[2., 6.], [3., 4.]]])
        targets = torch.tensor([[2., 10.]])
        latents = torch.zeros(1, 2, 1)
        value = inverse_objective(
            predicted, targets, latents, target_weights=[1., 0.],
            lower=[float("-inf"), 5.], upper=[float("inf"), 10.], other_head_weight=0.,
        )
        self.assertEqual(float(value), 0.)
        limited = inverse_objective(
            predicted, targets, latents, target_weights=[1., 0.],
            lower=[float("-inf"), 7.], other_head_weight=0.,
        )
        self.assertEqual(float(limited), .5)


if __name__ == "__main__":
    unittest.main()
