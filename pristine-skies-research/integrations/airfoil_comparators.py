"""Matched, batched surrogate-only comparisons for a frozen airfoil tandem model."""

from __future__ import annotations

import math
import time

import cma
import numpy as np
import torch

from .airfoil_tandem import HEADS, project_to_shape_support


POPULATION = 6
SIGMA0 = 0.2
RESPONSE_TOLERANCE = 1e-6
CMA_INVALID_PENALTY = 1e30


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _score_candidates(
    forward, basis, references, latents, conditions, targets, radius, batch_size, response_bounds,
    uncertainty_scale=None,
):
    # One forward score per candidate and goal. Support projection happens first for both methods.
    goal_count, candidate_count, mode_count = latents.shape
    n = goal_count * candidate_count
    flat = latents.reshape(n, mode_count)
    batches = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        goals = torch.arange(start, end, device=flat.device) // candidate_count
        shapes, raw_distance, fraction = project_to_shape_support(basis(flat[start:end]), references, radius)
        if uncertainty_scale is None:
            predictions = forward(shapes, conditions[goals])
            variance = 0.
        else:
            predictions, spread = forward.distribution(shapes, conditions[goals])
            variance = (spread * uncertainty_scale).square().mean(dim=1)
        error = (predictions - targets[goals]).square().mean(dim=1)
        ranking_error = error + variance
        shape_distance = torch.cdist(shapes.flatten(1), references).amin(dim=1)
        valid = torch.isfinite(ranking_error) & (shape_distance <= radius + max(1e-6, radius * 1e-5))
        if response_bounds is not None:
            lower, upper = response_bounds
            in_range = (predictions >= lower - RESPONSE_TOLERANCE) & (predictions <= upper + RESPONSE_TOLERANCE)
            valid &= in_range.all(dim=1)
        batches.append({
            "shapes": shapes,
            "proxy_error": error.masked_fill(~valid, torch.inf),
            "ranking_error": ranking_error.masked_fill(~valid, torch.inf),
            "predictions": predictions,
            "raw_shape_distance": raw_distance,
            "shape_distance": shape_distance,
            "retained_fraction": fraction,
            "valid": valid,
        })
    scored = {
        key: torch.cat([batch[key] for batch in batches]).unflatten(0, (goal_count, candidate_count))
        for key in batches[0]
    }
    return scored, len(batches)


def _best(candidates):
    losses = candidates["ranking_error"]
    goal = torch.arange(len(losses), device=losses.device)
    winner = losses.argmin(dim=1)
    return {name: values[goal, winner] for name, values in candidates.items()}


def _fit_receipt(best, calls, forward_batches, started, device):
    _synchronize(device)
    return dict(best, calls=calls, total_calls=calls * len(best["proxy_error"]),
                forward_batches=forward_batches, wall_seconds=time.perf_counter() - started)


def _create_strategies(initial, seed):
    children = np.random.SeedSequence(seed).spawn(len(initial))
    optimizers = []
    for center, child in zip(initial, children, strict=True):
        rng = np.random.default_rng(child)
        optimizers.append(cma.CMAEvolutionStrategy(center, SIGMA0, {
            "bounds": [-1.0, 1.0],
            "popsize": POPULATION,
            # pycma forwards (rows, cols) to this sampler. Each goal owns its own RNG.
            "randn": lambda rows, cols, rng=rng: rng.standard_normal((rows, cols)),
            "seed": np.nan,
            "verbose": -9,
            "verb_log": 0,
        }))
    return optimizers


@torch.inference_mode()
def compare_goals(
    forward, inverse, basis, references, initial_latents, conditions, targets,
    radius, seed, budgets=(6, 30), batch_size=256, response_bounds=None, uncertainty_scale=None,
):
    """Score inverse heads and prefix CMA-ES budgets on identical projected shapes.

    Pass frozen inference models and same-device tensors. Conditions and targets must
    use the forward training normalization. References are training geometries
    [geometry, surface, point] or flattened, and initial_latents are the per-goal
    training-archive centers in native basis units [goal, mode]. This function
    takes no candidate labels or test archive. Optional response_bounds are the
    per-output training minimum and maximum in the standardized response space.
    An optional calibrated uncertainty scale adds predictive variance to the
    ranking loss while preserving nominal error in the receipt.
    Candidates must satisfy projected geometry support and any response bounds.

    For each method return the winning projected geometry, proxy prediction, mean
    squared standardized error, projection metadata, candidate evaluations per
    goal, total evaluations, forward batches, and synchronized wall time. When
    all candidates for a goal are invalid, the receipt retains the first
    candidate's geometry and prediction, sets valid=False and proxy_error=inf. CMA
    samples six candidates around each supplied center every generation; the
    center sets the initial distribution and isn't scored separately. Smaller
    budgets are prefixes of the same per-goal optimization, including the same
    first generation. Only the surrogate is evaluated.
    """
    budgets = tuple(budgets)
    if not budgets or any(not isinstance(n, int) or n <= 0 or n % POPULATION for n in budgets):
        raise ValueError("CMA-ES budgets must be positive multiples of six.")
    if len(set(budgets)) != len(budgets) or batch_size < 1:
        raise ValueError("CMA-ES budgets must be distinct and the batch size positive.")
    radius = float(radius)
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("The shared geometry support radius must be finite and positive.")
    if conditions.ndim != 2 or targets.ndim != 2 or not len(conditions) or len(conditions) != len(targets):
        raise ValueError("Expected aligned, nonempty condition and target matrices.")
    bounds = basis.bounds
    if bounds.ndim != 1 or bounds.numel() < 2 or initial_latents.shape != (len(conditions), len(bounds)):
        raise ValueError("Expected one training-archive center per goal in a basis with at least two modes.")
    if references.ndim not in (2, 3) or not len(references):
        raise ValueError("Expected a nonempty training geometry reference matrix.")
    references = references.flatten(1)
    device = conditions.device
    inputs = (targets, initial_latents, bounds, references)
    if any(t.device != device or t.dtype != conditions.dtype for t in inputs):
        raise ValueError("Inputs must be on the same device and use the same floating-point dtype.")
    if not conditions.is_floating_point() or any(not torch.isfinite(t).all() for t in (*inputs, conditions)):
        raise ValueError("Inputs must contain only finite floating-point values.")
    if not (bounds > 0).all():
        raise ValueError("Every basis mode must have a positive scale limit.")
    if response_bounds is not None:
        lower, upper = response_bounds
        if any(t.shape != targets.shape[1:] or t.device != device or t.dtype != targets.dtype
               or not torch.isfinite(t).all() for t in response_bounds):
            raise ValueError("Response minima/maxima must align with the standardized training output columns.")
    if uncertainty_scale is not None and (uncertainty_scale.shape != targets.shape[1:]
            or uncertainty_scale.device != targets.device or uncertainty_scale.dtype != targets.dtype
            or not torch.isfinite(uncertainty_scale).all() or not (uncertainty_scale >= 0).all()):
        raise ValueError("Uncertainty scales must match the standardized outputs and be finite and nonnegative.")
        if not (lower <= upper).all():
            raise ValueError("Each response minimum must be less than or equal to its maximum.")

    _synchronize(device)
    started = time.perf_counter()
    tandem_latents = inverse(targets, conditions, bounds)
    if tandem_latents.shape != (len(conditions), HEADS, len(bounds)):
        raise ValueError(f"The inverse model must return {HEADS} proposals per goal.")
    tandem_scores, batches = _score_candidates(
        forward, basis, references, tandem_latents, conditions, targets, radius, batch_size, response_bounds, uncertainty_scale,
    )
    results = {"tandem": _fit_receipt(_best(tandem_scores), HEADS, batches, started, device)}

    started = time.perf_counter()
    initial = (initial_latents / bounds).clamp(-1.0, 1.0).cpu().numpy().astype(np.float64)
    strategies = _create_strategies(initial, seed)
    carry = []
    cumulative_batches = 0
    for count in range(POPULATION, max(budgets) + 1, POPULATION):
        points = [strategy.ask() for strategy in strategies]
        normalized = np.asarray(points)
        if not np.isfinite(normalized).all() or np.any(np.abs(normalized) > 1.0 + 1e-10):
            raise RuntimeError("CMA-ES returned a sample outside its normalized mode bounds.")
        latents = torch.as_tensor(normalized, dtype=bounds.dtype, device=device) * bounds
        scored, batches = _score_candidates(
            forward, basis, references, latents, conditions, targets, radius, batch_size, response_bounds, uncertainty_scale,
        )
        cumulative_batches += batches
        cma_scores = scored["ranking_error"].double()
        cma_scores = torch.where(
            scored["valid"], cma_scores.clamp_max(CMA_INVALID_PENALTY / 2), CMA_INVALID_PENALTY,
        )
        for strategy, population, scores in zip(
            strategies, points, cma_scores.cpu().tolist(), strict=True,
        ):
            strategy.tell(population, scores)
        carry.append(_best(scored))
        if count in budgets:
            all_generation_winners = {key: torch.stack([best[key] for best in carry], dim=1) for key in carry[0]}
            winner = _best(all_generation_winners)
            results[f"cma{count}"] = _fit_receipt(winner, count, cumulative_batches, started, device)
    return results

