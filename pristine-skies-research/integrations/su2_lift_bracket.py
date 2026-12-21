"""Choose a fixed incidence for the next matched-lift SU2 solve."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import math


ANGLE_EPSILON_DEG = 1e-7


def next_angle(
    samples: Mapping[float, float],
    tried_angles: Iterable[float],
    *,
    target_cl: float,
    angle_bounds: tuple[float, float],
    start_angle: float,
    tolerance: float = 1e-4,
) -> float | None:
    """Return an untried angle in degrees or None after matching or exhausting the probes.

    Samples must represent independently converged fixed-angle solves. Record failed
    angles in tried_angles only so they cannot affect interpolation or be replayed.
    """
    lower, upper = angle_bounds
    if not all(math.isfinite(x) for x in (lower, upper, upper - lower, target_cl, start_angle, tolerance)):
        raise ValueError("Fixed-angle search settings must be finite")
    if lower >= upper or tolerance <= 0:
        raise ValueError("Fixed-angle search requires ordered bounds and positive CL tolerance")

    converged = sorted(
        (angle, lift - target_cl)
        for angle, lift in samples.items()
        if lower <= angle <= upper and math.isfinite(lift)
    )
    if any(abs(error) <= tolerance for _, error in converged):
        return None

    tried = {angle for angle in tried_angles if lower <= angle <= upper}
    tried.update(angle for angle, _ in converged)

    def untried(angle: float) -> bool:
        return all(abs(angle - previous) > ANGLE_EPSILON_DEG for previous in tried)

    brackets = sorted(
        (b - a, a, fa, b, fb)
        for (a, fa), (b, fb) in zip(converged, converged[1:])
        if (fa < 0) != (fb < 0)
    )
    for width, a, fa, b, fb in brackets:
        secant = a - (fa / (fb - fa)) * width
        # Allow a local secant to polish a narrow neighborhood of the target.
        local_lift = max(abs(fa), abs(fb)) < .03
        close_sample = width <= .5 and min(abs(fa), abs(fb)) <= .001
        margin = ANGLE_EPSILON_DEG if local_lift or close_sample else width * .02
        if a + margin < secant < b - margin and untried(secant):
            return secant

        # Bisect the widest untested interval when a midpoint or secant probe failed.
        cuts = [a, *sorted(angle for angle in tried if a < angle < b), b]
        left, right = max(zip(cuts, cuts[1:]), key=lambda gap: gap[1] - gap[0])
        midpoint = left + (right - left) * .5
        if untried(midpoint):
            return midpoint

    if brackets:
        return None

    center = min(max(start_angle, lower), upper)
    if not converged and untried(center):
        return center

    direction = 1.
    if converged:
        center, error = min(converged, key=lambda item: abs(item[1]))
        direction = 1. if error < 0 else -1.
        nearby = min(
            (item for item in converged if abs(item[0] - center) > ANGLE_EPSILON_DEG),
            key=lambda item: abs(item[0] - center),
            default=None,
        )
        if nearby is not None:
            angle, other_error = nearby
            slope = (other_error - error) / (angle - center)
            if abs(slope) >= .01:
                correction = -error / slope
                direction = math.copysign(1., correction)
                step = min(abs(correction), 2.)
                predicted = min(max(center + direction * step, lower), upper)
                if untried(predicted):
                    return predicted

    # Expand on both sides: the lift response need not be monotone near stall.
    step = .5
    while step < upper - lower:
        for sign in (direction, -direction):
            probe = min(max(center + sign * step, lower), upper)
            if untried(probe):
                return probe
        step *= 2.

    for boundary in ((upper, lower) if direction > 0 else (lower, upper)):
        if untried(boundary):
            return boundary
    return None
