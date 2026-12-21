"""Supply reproducible conventional-aircraft geometry evidence for advisory cycles."""

import hashlib
import json
import math

from ps.core import ROOT, canonical, identity
from ps.geometry import GEOMETRY_REVISION, schema


FAMILY = "PS-RL-B00"
BENCHMARK = ROOT.parent / "Pristine_Skies_Benchmark" / "benchmark.v1.json"
SPAN_INDEX_BITS = 44
MAX_INDEX = (1 << SPAN_INDEX_BITS) - 1
DIMENSIONS = {
    "span_m": 2,
    "area_m2": 3,
    "taper": 5,
    "sweep_deg": 7,
    "tip_twist_deg": 11,
    "tc": 13,
    "body_length_m": 17,
    "tail_area_m2": 19,
    "tail_x_m": 23,
}


def radical_inverse(index, base):
    """Reverse the index digits as a fraction for a Halton coordinate."""
    numerator, denominator = 0, 1
    while index:
        index, digit = divmod(index, base)
        numerator = numerator * base + digit
        denominator *= base
    return numerator / denominator


def candidate_overrides(index, span_limit):
    bounds = schema(FAMILY)
    span_low, schema_span_high, _ = bounds["span_m"]
    span_high = min(schema_span_high, span_limit)
    # Distinct base-two fractions are exact through this declared index range.
    # Keep the mapped span farther apart than the largest local float spacing.
    if (span_high - span_low) / (1 << SPAN_INDEX_BITS) <= 2 * math.ulp(span_high):
        raise ValueError("The benchmark span interval cannot preserve distinct sequence coordinates")
    overrides = {}
    for name, base in DIMENSIONS.items():
        low, high, _ = bounds[name]
        if name == "span_m":
            high = span_high
        overrides[name] = low + (high - low) * radical_inverse(index, base)
    return overrides


def screen_iteration(index: int, benchmark_sha256: str) -> dict:
    """Calculate one geometry-only row without launching native tools or writing files."""
    if type(index) is not int or not 0 <= index <= MAX_INDEX:
        raise ValueError(f"Screen index must be an integer from 0 to {MAX_INDEX}")
    raw_benchmark = BENCHMARK.read_bytes()
    if hashlib.sha256(raw_benchmark).hexdigest() != benchmark_sha256:
        raise ValueError("The aircraft benchmark does not match the supplied frozen hash")
    span_limit = json.loads(raw_benchmark)["requirements"]["span"]["unfolded_span_m_max"]

    # campaign_geometry also imports scheduler utilities. Defer its import until
    # the scheduler and its helpers have finished loading.
    from .campaign_geometry import screen

    baseline_parameters, baseline = screen({}, span_limit)
    baseline_id = identity({
        "family": FAMILY, "parameters": baseline_parameters,
        "geometry_revision": GEOMETRY_REVISION, "benchmark": benchmark_sha256,
    })
    if index == 0:
        parameters, candidate = baseline_parameters, baseline
        candidate_id, parent_id = baseline_id, None
    else:
        parameters, candidate = screen(candidate_overrides(index, span_limit), span_limit)
        if parameters == baseline_parameters:
            raise ValueError("The nonbaseline sequence regenerated the baseline parameters")
        candidate_id = identity({"parent": baseline_id, "parameters": parameters})
        parent_id = baseline_id

    facts = {
        "iteration": index,
        "family": FAMILY,
        "assessment": "Analytic B00 geometry only. No surface-intersection, aeroelastic, or trimmed-flight check.",
        "geometry_screen_pass": candidate["geometry_screen_pass"],
        **candidate["screen_checks"],
        "nominal_span_m": round(candidate["span_m"], 6),
        "nominal_span_margin_m": round(span_limit - candidate["span_m"], 6),
        "nominal_span_change_m": round(candidate["span_m"] - baseline["span_m"], 6),
        "area_m2": round(candidate["area_m2"], 6),
        "area_change_m2": round(candidate["area_m2"] - baseline["area_m2"], 6),
        "aspect_ratio": round(candidate["aspect_ratio"], 6),
        "aspect_ratio_change": round(candidate["aspect_ratio"] - baseline["aspect_ratio"], 6),
        "mean_aerodynamic_chord_m": round(candidate["mac_m"], 6),
        "mean_aerodynamic_chord_change_m": round(candidate["mac_m"] - baseline["mac_m"], 6),
        "root_chord_m": round(candidate["chord_m"][0], 6),
        "tip_chord_m": round(candidate["chord_m"][-1], 6),
        "root_section_depth_m": round(candidate["nominal_section_depth_m"][0], 6),
        "sweep_deg": round(parameters["sweep_deg"], 6),
        "tip_twist_deg": round(parameters["tip_twist_deg"], 6),
        "body_length_m": round(parameters["body_length_m"], 6),
        "tail_area_m2": round(parameters["tail_area_m2"], 6),
        "tail_x_m": round(parameters["tail_x_m"], 6),
        "drag_coefficient": None,
        "burned_block_fuel_kg": None,
        "whole_aircraft_verified": None,
        "optimizer_eligible": False,
        "solver_calls": 0,
    }
    if len(canonical(facts).encode("utf-8")) >= 2048:
        raise ValueError("The geometry facts exceed the compact advisory input limit")
    return {
        "candidate_id": candidate_id, "parent_id": parent_id, "facts": facts,
        "inputs": {
            "sequence": "B00 Halton geometry exploration v1", "geometry_revision": GEOMETRY_REVISION,
            "benchmark_sha256": benchmark_sha256, "index": index, "parameters": parameters,
        },
    }
