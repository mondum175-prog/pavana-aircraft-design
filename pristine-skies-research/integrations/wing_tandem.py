"""Differentiable section-shape inverse design on an explicit 3D wing planform.

The canonical cloud is (batch, span station, upper/lower, chord sample, xyz).
Section heights vary. Chord, span, and the supplied planform coordinates stay fixed.
The forward model predicts dataset-specific aerodynamic labels from this cloud.
"""

import torch
from torch import nn
from torch.nn import functional as F


def _cloud_shape(clouds):
    if clouds.ndim != 5 or clouds.shape[2] != 2 or clouds.shape[-1] != 3:
        raise ValueError("Expected wing clouds with shape (batch, span, 2, chord, 3)")
    if clouds.shape[1] < 2 or clouds.shape[3] < 3:
        raise ValueError("Wing clouds need at least two span stations and three chord points")


def validate_wing_clouds(clouds, *, atol=1e-6):
    """Check the structured geometry before training or exporting."""
    _cloud_shape(clouds)
    if not torch.isfinite(clouds).all():
        raise ValueError("Wing clouds contain non-finite coordinates")
    upper, lower = clouds.unbind(dim=2)
    midline_x = (upper[..., 0] + lower[..., 0]) * .5
    if (midline_x.diff(dim=-1) <= 0).any():
        raise ValueError("Section midline x coordinates must increase from leading to trailing edge")
    span = clouds[..., 1].mean(dim=(2, 3))
    if (span.diff(dim=-1) <= 0).any():
        raise ValueError("Section centers must have distinct and increasing span coordinates")
    thickness = upper[..., 2] - lower[..., 2]
    if (thickness < -atol).any() or ((upper - lower)[..., 0, :].abs() > atol).any():
        raise ValueError("Wing sections must have ordered surfaces and a closed leading edge")


class WingPointNet(nn.Module):
    """Pointwise layers with shared and span-local pooling."""

    def __init__(self, condition_count, output_count):
        super().__init__()
        self.condition_count = condition_count
        self.point_layers = nn.Sequential(nn.Linear(9, 48), nn.SiLU(), nn.Linear(48, 64), nn.SiLU())
        self.shape_layers = nn.Sequential(nn.Linear(64 * 7, 128), nn.SiLU(), nn.Linear(128, 80), nn.SiLU())
        self.response = nn.Sequential(nn.Linear(80 + condition_count, 128), nn.SiLU(),
                                      nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, output_count))
        self.register_buffer("span_centers", torch.linspace(0., 1., 5))
        self.register_buffer("height_mean", torch.zeros(9, 2, 33))
        self.register_buffer("height_scale", torch.ones(9, 2, 33))

    def calibrate_geometry(self, training_clouds):
        """Expose section-scale variation after scaling the full wing by span."""
        validate_wing_clouds(training_clouds)
        height = training_clouds[..., 2]
        if height.shape[1:] != self.height_mean.shape:
            raise ValueError("Training requires the canonical nine-station, 33-point geometry")
        with torch.no_grad():
            deviation = height.std(dim=0, unbiased=False)
            noise_floor = deviation.square().mean().sqrt().clamp_min(1e-7) * .10
            self.height_mean.copy_(height.mean(dim=0))
            self.height_scale.copy_(deviation.clamp_min(noise_floor))

    def encode(self, clouds):
        _cloud_shape(clouds)
        x, y, z = clouds.unbind(dim=-1)
        chord_start = x.amin(dim=(2, 3), keepdim=True)
        chord = x.amax(dim=(2, 3), keepdim=True) - chord_start
        chord_fraction = (x - chord_start) / chord.clamp_min(1e-8)
        station_y = y.mean(dim=(2, 3))
        span = (station_y - station_y[:, :1]) / (station_y[:, -1:] - station_y[:, :1]).clamp_min(1e-8)
        side = clouds.new_tensor([1., -1.]).view(1, 1, 2, 1).expand_as(x)
        relative_height = ((z - self.height_mean) / self.height_scale
                           if z.shape[1:] == self.height_mean.shape else torch.zeros_like(z))
        midpoint = z.mean(dim=2, keepdim=True)
        chord_line = torch.lerp(midpoint[..., :1], midpoint[..., -1:], chord_fraction.mean(2, keepdim=True))
        local_camber = 40 * (midpoint - chord_line) / chord.clamp_min(1e-8)
        local_thickness = 10 * (z[:, :, :1] - z[:, :, 1:]) / chord.clamp_min(1e-8)
        values = torch.cat((clouds, chord_fraction.unsqueeze(-1),
                            span[:, :, None, None, None].expand_as(clouds[..., :1]),
                            side.unsqueeze(-1), relative_height.unsqueeze(-1),
                            local_camber.expand_as(z).unsqueeze(-1),
                            local_thickness.expand_as(z).unsqueeze(-1)), dim=-1)
        encoded = self.point_layers(values)
        section = encoded.mean(dim=(2, 3))
        weights = torch.softmax(-0.5 * ((span.unsqueeze(-1) - self.span_centers) / .16).square(), dim=1)
        regional = (weights.transpose(1, 2) @ section).flatten(1)
        return self.shape_layers(torch.cat((encoded.amax(dim=(1, 2, 3)), section.mean(dim=1), regional), dim=-1))

    def predict_from_features(self, features, conditions):
        return self.response(torch.cat((features, conditions), dim=-1))

    def forward(self, clouds, conditions):
        return self.predict_from_features(self.encode(clouds), conditions)


class WingShapeBasis(nn.Module):
    """Fit a train-only basis of section camber and square-root half-thickness."""

    def __init__(self, training_clouds, modes=24, planform=None):
        super().__init__()
        clouds = torch.as_tensor(training_clouds, dtype=torch.float32)
        validate_wing_clouds(clouds)
        if len(clouds) < 2 or modes < 1:
            raise ValueError("Fit a shape basis using at least two training wings and one mode")
        reference = clouds[0] if planform is None else torch.as_tensor(planform, dtype=clouds.dtype, device=clouds.device)
        validate_wing_clouds(reference.unsqueeze(0))
        if reference.shape != clouds.shape[1:]:
            raise ValueError("Reference planform must use the same span and chord sampling grid")
        coordinates = self._geometry_coordinates(clouds)
        mean = coordinates.mean(0)
        centered = coordinates - mean
        driver = "gesvd" if centered.is_cuda else None
        _, singular, vectors = torch.linalg.svd(centered, full_matrices=False, driver=driver)
        modes = min(modes, int((singular > singular[0] * 1e-6).sum()))
        if modes == 0:
            raise ValueError("Training geometry has no measurable section variation")
        components = vectors[:modes].contiguous()
        scale = singular[:modes] / (len(clouds) - 1) ** .5
        latents = centered @ components.T / scale
        self.register_buffer("planform", reference[..., :2].contiguous())
        self.register_buffer("mean", mean)
        self.register_buffer("components", components)
        self.register_buffer("scale", scale)
        self.register_buffer("bounds", latents.abs().amax(0))
        self.register_buffer("shape_min", coordinates.amin(0))
        self.register_buffer("shape_max", coordinates.amax(0))

    @property
    def mode_count(self):
        return self.components.shape[0]

    @classmethod
    def from_weights(cls, state):
        basis = cls.__new__(cls)
        nn.Module.__init__(basis)
        for name in ("planform", "mean", "components", "scale", "bounds", "shape_min", "shape_max"):
            basis.register_buffer(name, state[name])
        return basis

    @staticmethod
    def _geometry_coordinates(clouds):
        upper, lower = clouds[..., 2].unbind(dim=-2)
        camber = (upper + lower) * .5
        root_half_thickness = ((upper - lower) * .5).clamp_min(0).sqrt()
        return torch.cat((camber.flatten(-2), root_half_thickness.flatten(-2)), dim=-1)

    def encode(self, clouds):
        _cloud_shape(clouds)
        if clouds.shape[1:-1] != self.planform.shape[:-1]:
            raise ValueError("Wing sampling grid does not match the shape basis")
        return (self._geometry_coordinates(clouds) - self.mean) @ self.components.T / self.scale

    def decode(self, latents, template=None):
        """Return clouds while keeping the supplied planform and edge topology."""
        if latents.ndim not in (2, 3) or latents.shape[-1] != self.mode_count:
            raise ValueError("Expected inverse latents with shape (batch, [heads,] modes)")
        bounded = torch.clamp(latents, min=-self.bounds, max=self.bounds)
        coordinates = (bounded * self.scale) @ self.components + self.mean
        coordinates = torch.clamp(coordinates, min=self.shape_min, max=self.shape_max)
        span_count, _, chord_count, _ = self.planform.shape
        camber, thickness_root = coordinates.unflatten(-1, (2, span_count, chord_count)).unbind(dim=-3)
        thickness = thickness_root.square()
        thickness = torch.cat((torch.zeros_like(thickness[..., :1]), thickness[..., 1:]), dim=-1)
        z = torch.stack((camber + thickness, camber - thickness), dim=-2)
        xy = self.planform
        if template is not None:
            _cloud_shape(template)
            if template.shape[:-1] != (len(latents), *xy.shape[:-1]):
                raise ValueError("Each inverse request requires a compatible planform template")
            xy = template[..., :2]
            if latents.ndim == 3:
                xy = xy.unsqueeze(1)
        return torch.cat((xy.expand(*z.shape, 2), z.unsqueeze(-1)), dim=-1)

    def forward(self, latents, template=None):
        return self.decode(latents, template)


class WingTandemInverse(nn.Module):
    """Generate a small set of bounded section-shape candidates per target."""

    def __init__(self, condition_count, output_count, mode_count, heads=3):
        super().__init__()
        if mode_count < 1 or heads < 1:
            raise ValueError("The inverse needs at least one mode and one proposal head")
        self.mode_count = mode_count
        self.heads = heads
        self.mapping = nn.Sequential(nn.Linear(condition_count + output_count, 128), nn.SiLU(),
                                     nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, heads * mode_count))

    def forward(self, targets, conditions, bounds):
        raw = self.mapping(torch.cat((targets, conditions), dim=-1))
        return raw.reshape(-1, self.heads, self.mode_count).tanh() * bounds


def freeze_forward(model):
    """Freeze parameters and clear stale training grads before inverse fitting."""
    model.eval().requires_grad_(False)
    model.zero_grad(set_to_none=True)
    return model


def frozen_forward_predictions(model, basis, latents, conditions, template=None):
    """Score decoded wing clouds with gradients to the inverse, through a fixed forward model."""
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("Use freeze_forward before evaluating the inverse training objective")
    if latents.ndim != 3 or conditions.ndim != 2 or len(latents) != len(conditions):
        raise ValueError("Expected matching batches of multi-head latents and flight conditions")
    clouds = basis(latents, template)
    _, heads, _ = latents.shape
    repeated = conditions.repeat_interleave(heads, dim=0)
    return model(clouds.flatten(0, 1), repeated).unflatten(0, (-1, heads))


def inverse_objective(predicted, targets, latents, reference_latents=None, *, target_weights=None,
                      lower=None, upper=None, anchor_weight=.03, other_head_weight=.25, constraint_weight=1.):
    """Performance-cycle loss with optional one-sided limits and a geometry anchor.

    Targets and limits use the same units or scaling as the forward outputs.
    Each inequality applies to a response column. Unsupplied bounds may be infinite.
    """
    error = (predicted - targets[:, None]).square()
    if target_weights is not None:
        weights = torch.as_tensor(target_weights, device=error.device, dtype=error.dtype)
        if weights.ndim == 2:
            weights = weights[:, None]
        loss = (error * weights).sum(dim=-1) / weights.sum(dim=-1).clamp_min(1e-8)
    else:
        loss = error.mean(dim=-1)
    if lower is not None:
        limit = torch.as_tensor(lower, device=error.device, dtype=error.dtype)
        loss = loss + constraint_weight * F.relu(limit.unsqueeze(-2) - predicted).square().mean(dim=-1)
    if upper is not None:
        limit = torch.as_tensor(upper, device=error.device, dtype=error.dtype)
        loss = loss + constraint_weight * F.relu(predicted - limit.unsqueeze(-2)).square().mean(dim=-1)
    if reference_latents is not None:
        anchor = (latents - reference_latents[:, None]).square().mean(dim=-1)
        loss = loss + anchor_weight * anchor
    return (1 - other_head_weight) * loss.amin(dim=1).mean() + other_head_weight * loss.mean()
