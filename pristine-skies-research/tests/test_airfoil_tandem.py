"""Targeted regression checks for geometry grouping and frozen-forward gradients."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

if importlib.util.find_spec("torch"):
    import torch
    from integrations.airfoil_tandem import (
        Dataset, Inverse, PointNet, ShapeBasis, copy_weights, cosine_grid,
        profile_from_file, project_to_shape_support, split_groups, write_profile,
    )
else:
    torch = None


@unittest.skipUnless(torch, "Install the optional airfoil research runtime")
class AirfoilTandemTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        x = cosine_grid()
        thickness = np.sqrt(x) * (1 - x)
        camber = x * (1 - x)
        self.shapes = np.stack([
            np.stack((thickness * scale + camber * scale**2, -thickness * scale + camber * scale**2))
            for scale in np.linspace(.08, .19, 24, dtype=np.float32)
        ])

    def test_same_shape_with_different_source_ids_cannot_leak(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "airfoils.npz"
            shapes = np.concatenate((self.shapes, self.shapes[:2]))
            np.savez(source, shapes=shapes, x=cosine_grid(), conditions=np.ones((26, 1)),
                     outputs=np.ones((26, 1)), group_ids=np.arange(26),
                     condition_names=["mach"], output_names=["cl"])
            dataset = Dataset.load(source)
            folds = split_groups(dataset.groups, 71)
            groups = [set(dataset.groups[indices]) for indices in folds.values()]
            self.assertEqual(dataset.groups[0], dataset.groups[24])
            self.assertEqual(dataset.groups[1], dataset.groups[25])
            self.assertEqual(len(set.union(*groups)), sum(map(len, groups)))

    def test_frozen_forward_passes_gradients_to_inverse_only(self):
        basis = ShapeBasis(self.shapes, 6)
        forward = PointNet(2, 3).eval().requires_grad_(False)
        inverse = Inverse(2, 3, len(basis.bounds))
        baseline = copy_weights(forward)
        previous_inverse = copy_weights(inverse)
        conditions, target = torch.rand(4, 2), torch.rand(4, 3)
        shapes = basis(inverse(target, conditions, basis.bounds))
        predicted = forward(shapes[:, 0], conditions)
        loss = (predicted - target).square().mean()
        loss.backward()
        torch.optim.SGD(inverse.parameters(), lr=.1).step()
        self.assertTrue(all(p.grad is None for p in forward.parameters()))
        self.assertTrue(all(torch.equal(baseline[name], value) for name, value in copy_weights(forward).items()))
        self.assertTrue(any(not torch.equal(previous_inverse[name], value) for name, value in copy_weights(inverse).items()))
        self.assertTrue(torch.all(shapes[:, :, 0] >= shapes[:, :, 1]))

    def test_point_permutation_and_airfoil_round_trip(self):
        model = PointNet(2, 3)
        shape = torch.as_tensor(self.shapes[:1])
        scrambled = torch.randperm(2 * len(cosine_grid()))
        self.assertTrue(torch.allclose(model.encode(shape), model.encode(shape, scrambled), atol=1e-6))
        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory) / "test.dat"
            write_profile(profile, shape[0])
            self.assertTrue(torch.allclose(profile_from_file(profile), shape[0], atol=1e-6))

    def test_outlying_proposals_return_to_the_same_support_radius(self):
        source = torch.as_tensor(self.shapes[:2])
        outlier = torch.as_tensor(self.shapes[-1:])
        raw = torch.cat((source[:1], outlier))
        shape, original_distance, retained = project_to_shape_support(raw, source.flatten(1), .05)
        self.assertTrue(torch.equal(shape[0], source[0]))
        self.assertGreater(float(original_distance[1]), .05)
        self.assertLess(float(retained[1]), 1)
        self.assertLess(float(torch.cdist(shape.flatten(1), source.flatten(1)).min(1).values[1]), .05)
        self.assertTrue(torch.all(shape[:, 0] >= shape[:, 1]))


if __name__ == "__main__":
    unittest.main()
