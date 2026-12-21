"""Apply a fixed advisory rule to eligible wing options entirely on this host."""

import math
import re

from ps.core import read


POLICY_SCHEMA = "pavana-fixed-wing-advisor-v1"
STRATEGIES = ("lowest-prediction", "near-incumbent", "diverse")
POLICY_FIELDS = {"schema", "model_tag", "strategy", "synthetic_prompt_sha256"}


def load_policy(path):
    policy = read(path)
    if type(policy) is not dict or set(policy) != POLICY_FIELDS or policy["schema"] != POLICY_SCHEMA:
        raise ValueError(f"Expected the four fields of a {POLICY_SCHEMA} advisor receipt")
    if policy["strategy"] not in STRATEGIES:
        raise ValueError(f"Unknown fixed advisor strategy: {policy['strategy']!r}")
    tag = policy["model_tag"]
    if type(tag) is not str or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,199}", tag) is None:
        raise ValueError("Expected an exact model tag in the advisor receipt")
    prompt_hash = policy["synthetic_prompt_sha256"]
    if type(prompt_hash) is not str or re.fullmatch(r"[0-9a-fA-F]{64}", prompt_hash) is None:
        raise ValueError("Expected a SHA-256 hex digest of the synthetic advisor prompt")
    return policy


def rank_options(options, bounds, strategy, anchor, history=()):
    """Order existing options with a fixed rule, using only normalized local data."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown fixed advisor strategy: {strategy!r}")
    scales = tuple(map(float, bounds))
    if len(scales) != 6 or not all(math.isfinite(scale) and scale > 0 for scale in scales):
        raise ValueError("Expected six finite positive wing offset bounds")

    def normalize(offsets):
        point = tuple(float(value) / scale for value, scale in zip(offsets, scales, strict=True))
        if not all(math.isfinite(value) for value in point):
            raise ValueError("Wing offsets must be finite")
        return point

    incumbent = normalize(anchor)
    archive = tuple(map(normalize, history)) if strategy == "diverse" else ()
    archive = archive or (incumbent,)

    def rank_key(option):
        point = normalize(option["offsets"])
        distance = math.dist(point, incumbent)
        if strategy == "near-incumbent":
            return (distance,)
        if strategy == "diverse":
            return (-min(math.dist(point, earlier) for earlier in archive), distance)
        prediction = option.get("predicted_matched_drag_ratio_vs_anchor")
        if type(prediction) not in (int, float) or not math.isfinite(prediction) or prediction <= 0:
            prediction = math.inf
        return (prediction, distance)

    return sorted(options, key=rank_key)
