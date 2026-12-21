"""Smooth interior-station camber controls under the existing A-71 native contract."""

from dataclasses import replace
import re

import numpy as np

from . import vspaero_airfoil_optimize_native as native
from . import vspaero_airfoil_study as study


BASIS_VERSION = "pavana-airfoil-camber-bernstein-v1"
PARAMETERS = (*native.PARAMETERS, "mid_camber_offset_over_chord", "reflex_camber_offset_over_chord")
LIMITS = np.array([.0075, .01125, .002, .002])

# The interior factors make both added modes and their first derivatives vanish at both edges.
_chord = study.X
_mid = np.sqrt(_chord) * (1 - _chord) ** 2 * _chord
_reflex = _mid * (2 * _chord - 1)
_ADDITIONAL_MODES = np.stack((_mid / np.max(np.abs(_mid)), _reflex / np.max(np.abs(_reflex))))


def proposal(base, controls):
    """Apply four chord-normalized camber controls with unchanged pointwise thickness."""
    offsets = np.asarray(controls, dtype=float)
    if offsets.shape != LIMITS.shape or not np.isfinite(offsets).all() or np.any(np.abs(offsets) > LIMITS):
        raise ValueError("Supply four finite camber controls within their declared limits")
    profile = np.asarray(base, dtype=float)
    if profile.shape != (2, len(study.X)) or not np.isfinite(profile).all():
        raise ValueError("The archived section must contain two finite surfaces on the native chord grid")

    with_legacy_camber = study.perturb(profile, *offsets[:2], study.THIN)
    if not np.any(offsets[2:]):
        return with_legacy_camber

    # Unit-peak modes bound the additional displacement to the sum of the two coefficients.
    # Moving both surfaces by the same displacement preserves the entire thickness distribution.
    extra_camber = offsets[2:] @ _ADDITIONAL_MODES
    section = with_legacy_camber + extra_camber[None, :]
    if not np.allclose(section[0] - section[1], profile[0] - profile[1], rtol=0, atol=1e-14):
        raise ValueError("Camber modification changed the archived pointwise thickness")
    return section


def evaluate(design_id, controls, base, ref, cohort, lineage, *, timeout=240, solver_threads=1):
    """Solve three direct matched-lift points using the existing VSPAERO evaluator."""
    if (not isinstance(design_id, str) or not re.fullmatch(r"[a-z][a-z0-9-]{2,39}", design_id)
            or re.fullmatch(r"con|prn|aux|nul|com[0-9]|lpt[0-9]", design_id)):
        raise ValueError("Use a valid and non-reserved native case directory name")
    if replace(cohort, directory=study.THIN.directory) != study.THIN:
        raise ValueError("Airfoil shape replay requires the existing thin-camber solver cohort")

    offsets = np.asarray(controls, dtype=float)
    section = proposal(base, offsets)
    folder = cohort.directory / design_id

    def solve(angles):
        return native.native_cases(folder, section, angles, ref, cohort, lineage, timeout,
                                   solver_threads=solver_threads)

    sweep = solve(study.ANGLES)
    points = []
    status = "native_failed"
    if sweep["status"] == "accepted":
        fields = ("target_cl", "status", "actual_cl", "cl_error", "alpha_deg", "cdiw", "cmy",
                  "receipt_path", "error")
        for target in native.TARGETS:
            point = native.matched_point(target, sweep["rows"], solve)
            points.append({key: point[key] for key in fields if key in point})
        status = "matched" if all(point["status"] == "matched" for point in points) else "not_matched"

    return {"id": design_id, "status": status, "offsets": offsets.tolist(), "points": points,
            "sweep": sweep["path"], "error": sweep.get("error")}

