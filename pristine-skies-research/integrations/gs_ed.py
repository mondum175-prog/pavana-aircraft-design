"""Geometry-only adaptation of Yang et al.'s Gaussian stochastic encoder–decoder."""

from __future__ import annotations

import torch
from torch import nn


LATENT_COUNT = 18
TRAIN_SAMPLES = 4
INFERENCE_SAMPLES = 16
KL_WEIGHT = 1e-5


class GaussianSurrogate(nn.Module):
    """Predict normalized coefficients from the shared upper/lower ordinate grid.

    Yang et al. also encode cruise pressure and skin friction. Those channels are
    omitted here so the model can be tested on the same inputs as PAVANA PointNet.
    """

    def __init__(self, condition_count: int, output_count: int):
        super().__init__()
        channels = (2, 16, 32, 64)
        blocks = [nn.Sequential(nn.Conv1d(left, right, 3, stride=2, padding=1),
                                nn.AvgPool1d(2), nn.LeakyReLU(0.2))
                  for left, right in zip(channels[:-1], channels[1:], strict=True)]
        self.encoder = nn.Sequential(*blocks, nn.Flatten(start_dim=1))
        self.latent_mean = nn.Linear(channels[-1], LATENT_COUNT)
        self.latent_log_variance = nn.Linear(channels[-1], LATENT_COUNT)
        widths = (LATENT_COUNT + condition_count, 128, 256, 128)
        layers = [nn.Sequential(nn.Linear(left, right), nn.BatchNorm1d(right), nn.LeakyReLU(0.2))
                  for left, right in zip(widths[:-1], widths[1:], strict=True)]
        self.decoder = nn.Sequential(*layers, nn.Linear(widths[-1], output_count))

        generator = torch.Generator(device="cpu").manual_seed(21956)
        half = torch.randn(INFERENCE_SAMPLES // 2, LATENT_COUNT, generator=generator)
        self.register_buffer("inference_noise", torch.cat((half, -half)), persistent=False)

    def _encode(self, shapes):
        if shapes.ndim != 3 or shapes.shape[1:] != (2, 65):
            raise ValueError("Expected ordinate tensors with shape (batch, 2, 65)")
        encoded = self.encoder(shapes * 10.0)
        return self.latent_mean(encoded), self.latent_log_variance(encoded).clamp(-12.0, 6.0)

    def _predict(self, mean, log_variance, conditions, noise):
        latent = mean[:, None, :] + noise * torch.exp(0.5 * log_variance[:, None, :])
        inputs = torch.cat((latent, conditions[:, None, :].expand(-1, latent.shape[1], -1)), dim=-1)
        # The four decoder samples per example leave BatchNorm with at least four
        # rows even when the final training minibatch has one example.
        prediction = self.decoder(inputs.flatten(0, 1))
        return prediction.unflatten(0, (latent.shape[0], latent.shape[1]))

    def draws(self, shapes, conditions):
        """Return fixed latent draws in identical order across operating points."""
        mean, log_variance = self._encode(shapes)
        return self._predict(mean, log_variance, conditions, self.inference_noise)

    def distribution(self, shapes, conditions):
        """Return predictive mean and sample standard deviation in evaluation mode."""
        std, average = torch.std_mean(self.draws(shapes, conditions), dim=1, unbiased=True)
        return average, std

    def forward(self, shapes, conditions):
        mean, _ = self.distribution(shapes, conditions)
        return mean

    def training_loss(self, shapes, conditions, labels):
        """Average sampled squared error with the Gaussian latent KL penalty."""
        mean, log_variance = self._encode(shapes)
        noise = torch.randn((len(shapes), TRAIN_SAMPLES, LATENT_COUNT), dtype=mean.dtype, device=mean.device)
        prediction = self._predict(mean, log_variance, conditions, noise)
        squared_error = 0.5 * (prediction - labels[:, None, :]).square().sum(dim=-1).mean()
        kl = 0.5 * (mean.square() + log_variance.exp() - log_variance - 1).sum(dim=-1).mean()
        return squared_error + KL_WEIGHT * kl
