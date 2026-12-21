"""Learn a conventional wing planform proposal from observed catalog geometry."""

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .core import ROOT, code_hash, digest, read, save
from .learning import train_policy


SNAPSHOT = ROOT / "data" / "aircraft_catalog_521.json"
TARGETS = ("span_m", "area_m2")
ENGINE_TYPES = ("jet", "turboprop", "piston", "other")
FEATURES = (
    "standardized_log_mtow_kg", "standardized_log_length_m", *ENGINE_TYPES,
    "proposed_span_standardized_log", "proposed_area_standardized_log",
    "remaining_fraction", "bias",
)
SEEDS = (11, 23, 37)
SPLIT_SEED = 521
HORIZON = 4
STEP = 0.8
LIMIT = 3.2
REQUIRED = {"row", "model", "manufacturer", "sources", "engine_type", "mtow_lb", "length_m", *TARGETS}


def positive(value):
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value) and value > 0
    )


def manufacturer_group(name, model):
    label = re.sub(r"[^a-z0-9]+", " ", name.casefold()).strip()
    aliases = (
        ("airbus", ("airbus",)),
        ("boeing-douglas", ("boeing", "douglas", "mcdonnell")),
        ("cessna-columbia", ("cessna", "lancair")),
        ("beech-raytheon-hawker", ("beech", "raytheon", "hawker", "hawker siddeley")),
        ("bombardier-canadair-learjet", ("bombardier", "canadair", "learjet")),
        ("gulfstream-iai", ("gulfstream", "iai", "israeli aerospace")),
        ("de-havilland-canada", ("dehavilland", "de havilland", "viking")),
        ("british-aerospace-avro", ("british aerospace", "avro", "british aircraft corporation", "bac")),
        ("dornier", ("dornier", "ruag", "general atomics aerotec")),
        ("piper-aerostar", ("piper", "smith aerostar")),
        ("commander", ("aero commander", "rockwell")),
        ("fairchild-swearingen", ("fairchild", "swearingen")),
        ("vulcanair-partenavia", ("vulcan", "partenavia")),
    )
    for group, stems in aliases:
        if any(stem in label for stem in stems):
            return group
    return label or model.casefold().split()[0]


def engine_group(description):
    name = str(description or "").casefold().replace("-", " ")
    if "turboprop" in name or "turbo prop" in name:
        return "turboprop"
    if "jet" in name or "turbofan" in name or "turbo fan" in name:
        return "jet"
    if "piston" in name or "reciprocating" in name:
        return "piston"
    return "other"


def samples(document):
    if document.get("format") != "pristine-skies-aircraft-catalog-snapshot-v1":
        raise ValueError("Unsupported aircraft catalog snapshot format")
    columns = document["columns"]
    if len(set(columns)) != len(columns) or not REQUIRED.issubset(columns):
        raise ValueError("Catalog snapshot lacks required planform fields")
    included, exclusions = [], Counter()
    seen = set()
    for values in document["rows"]:
        if len(values) != len(columns):
            raise ValueError("Catalog row does not match its column schema")
        row = dict(zip(columns, values))
        row_number = row["row"]
        if type(row_number) is not int or row_number < 2 or row_number in seen:
            raise ValueError("Expected unique positive worksheet row numbers")
        seen.add(row_number)
        if not row["model"] or not row["sources"]:
            raise ValueError(f"Missing aircraft identity or provenance at row {row_number}")
        if not positive(row["mtow_lb"]) or not positive(row["length_m"]):
            exclusions["missing takeoff mass or length"] += 1
            continue
        length = row["length_m"]
        span, area = (row[key] if positive(row[key]) else None for key in TARGETS)
        # Reject unusable proportions without replacing any number in the source.
        if span is not None and not 0.30 <= span / length <= 3.0:
            span = None
        if area is not None and not 0.015 <= area / length**2 <= 1.0:
            area = None
        if span is None and area is None:
            exclusions["missing or implausible planform labels"] += 1
            continue
        included.append({
            "row": row_number, "model": row["model"], "sources": row["sources"],
            "group": manufacturer_group(row["manufacturer"] or "", row["model"]),
            "context": [math.log(row["mtow_lb"] * 0.45359237), math.log(length)],
            "engine": engine_group(row["engine_type"]),
            "values": [span, area],
        })
    return included, dict(exclusions)


def partition(records):
    groups = defaultdict(list)
    for record in records:
        groups[record["group"]].append(record)
    names = sorted(groups)
    order = np.random.default_rng(SPLIT_SEED).permutation(names).tolist()
    partitions = {}
    # A whole manufacturer group belongs to only one partition.
    for name in ("test", "validation"):
        count = 0
        chosen = []
        while count < len(records) * 0.15 and len(order) > 2:
            chosen.append(order.pop())
            count += len(groups[chosen[-1]])
        partitions[name] = [record for group in chosen for record in groups[group]]
    partitions["train"] = [record for group in order for record in groups[group]]
    for name, subset in partitions.items():
        if len(subset) < 20 or any(
            sum(row["values"][i] is not None for row in subset) < 5
            for i in range(len(TARGETS))
        ):
            raise ValueError(f"Insufficient independent catalog labels in the {name} partition")
    return partitions


def normalization(records):
    contexts = np.array([row["context"] for row in records], dtype=float)
    targets = [
        np.log([r["values"][i] for r in records if r["values"][i] is not None])
        for i in range(len(TARGETS))
    ]
    return {
        "context_mean": contexts.mean(axis=0).tolist(),
        "context_scale": np.maximum(contexts.std(axis=0), 0.1).tolist(),
        "target_mean": [float(target.mean()) for target in targets],
        "target_scale": [max(float(target.std()), 0.1) for target in targets],
    }


def context_vector(record, norm):
    scaled = (np.asarray(record["context"]) - norm["context_mean"]) / np.asarray(norm["context_scale"])
    return np.array([*np.clip(scaled, -4, 4), *(float(record["engine"] == name) for name in ENGINE_TYPES)])


def observed(record, norm):
    mask = np.array([value is not None for value in record["values"]])
    labels = np.zeros(len(TARGETS))
    labels[mask] = (
        np.log([value for value in record["values"] if value is not None])
        - np.asarray(norm["target_mean"])[mask]
    ) / np.asarray(norm["target_scale"])[mask]
    return labels, mask


def state(context, point, remaining):
    return np.array([*context, *point, remaining / HORIZON, 1.0])


class CatalogEnvironment:
    """Four bounded proposal moves with a geometry-only terminal reward."""

    action_size = len(TARGETS)

    def __init__(self, records, norm):
        self.groups = defaultdict(list)
        for record in records:
            self.groups[record["group"]].append((context_vector(record, norm), *observed(record, norm)))
        self.group_names = sorted(self.groups)

    def reset(self, seed=None):
        rng = np.random.default_rng(seed)
        group = self.groups[self.group_names[int(rng.integers(len(self.group_names)))]]
        self.context, self.actual, self.mask = group[int(rng.integers(len(group)))]
        self.point = np.zeros(self.action_size)
        self.remaining = HORIZON
        return state(self.context, self.point, self.remaining), {}

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if (
            self.remaining < 1 or action.shape != (self.action_size,)
            or not np.isfinite(action).all() or (np.abs(action) > 1).any()
        ):
            raise ValueError("Expected a finite bounded planform move during an open episode")
        self.point = np.clip(self.point + STEP * action, -LIMIT, LIMIT)
        self.remaining -= 1
        done = self.remaining == 0
        loss = np.mean((self.point[self.mask] - self.actual[self.mask]) ** 2) if done else 0.0
        return state(self.context, self.point, self.remaining), -float(loss), done, False, {}


def reinforce_point(context, weights):
    point = np.zeros(len(TARGETS))
    for remaining in range(HORIZON, 0, -1):
        action = np.tanh(weights @ state(context, point, remaining))
        point = np.clip(point + STEP * action, -LIMIT, LIMIT)
    return point


def fit_ridge(records, norm):
    design = np.array([[*context_vector(row, norm), 1.0] for row in records])
    labels, mask = (np.stack(x) for x in zip(*(observed(row, norm) for row in records)))
    counts = Counter(row["group"] for row in records)
    weights = np.array([1 / counts[row["group"]] for row in records])
    penalty = np.eye(design.shape[1]) * 0.1
    penalty[-1, -1] = 0
    coefficients = []
    for i in range(len(TARGETS)):
        keep = mask[:, i]
        x = design[keep]
        wx = x * weights[keep, None]
        coefficients.append(np.linalg.solve(x.T @ wx + penalty, wx.T @ labels[keep, i]))
    return np.array(coefficients)


def comparison(records, norm, predictions):
    scores = defaultdict(list)
    errors = [[] for _ in TARGETS]
    receipts = []
    for row in records:
        estimate = predictions(context_vector(row, norm))
        target, mask = observed(row, norm)
        loss = float(np.mean((estimate[mask] - target[mask]) ** 2))
        scores[row["group"]].append(loss)
        dimensions = np.exp(estimate * norm["target_scale"] + norm["target_mean"])
        for i in range(len(TARGETS)):
            if mask[i]:
                errors[i].append(abs(dimensions[i] - row["values"][i]) / row["values"][i])
        receipts.append({
            "sheet_row": row["row"], "model": row["model"], "manufacturer_group": row["group"],
            "sources": row["sources"], "actual": row["values"], "proposed": dimensions.tolist(),
        })
    return ({
        "manufacturer_balanced_standardized_mse": float(np.mean([np.mean(v) for v in scores.values()])),
        "span_mean_absolute_percent_error": 100 * float(np.mean(errors[0])),
        "area_mean_absolute_percent_error": 100 * float(np.mean(errors[1])),
    }, receipts)


def train_catalog(path, episodes, name):
    if episodes < 1:
        raise ValueError("Positive episodes per seed required")
    document = read(path)
    records, exclusions = samples(document)
    splits = partition(records)
    train = splits["train"]
    norm = normalization(train)
    env = CatalogEnvironment(train, norm)
    attempts = []
    for seed in SEEDS:
        weights, history = train_policy(env, episodes, seed)
        validation, _ = comparison(splits["validation"], norm, lambda c: reinforce_point(c, weights))
        attempts.append({
            "seed": seed, "weights": weights.tolist(), "validation": validation,
            "training_episodes": len(history), "catalog_reward_evaluations": sum(r["evaluations"] for r in history),
            "mean_first_100_rewards": float(np.mean([r["reward"] for r in history[:100]])),
            "mean_last_100_rewards": float(np.mean([r["reward"] for r in history[-100:]])),
        })
    metric = "manufacturer_balanced_standardized_mse"
    chosen = min(attempts, key=lambda row: row["validation"][metric])
    weights = np.asarray(chosen["weights"])
    ridge = fit_ridge(train, norm)
    def ridge_point(context):
        return np.clip(ridge @ np.array([*context, 1]), -LIMIT, LIMIT)

    ridge_validation, _ = comparison(splits["validation"], norm, ridge_point)
    test = splits["test"]
    rl_test, rl_receipts = comparison(test, norm, lambda c: reinforce_point(c, weights))
    ridge_test, ridge_receipts = comparison(test, norm, ridge_point)
    constant_test, _ = comparison(test, norm, lambda c: np.zeros(len(TARGETS)))
    report = {
        "classification": "CATALOG GEOMETRY PRETRAINING",
        "source": document["source_url"], "source_range": document["source_range"],
        "dataset_path": str(Path(path).resolve()), "dataset_sha256": digest(path), "code_revision": code_hash(),
        "catalog_rows": len(document["rows"]), "eligible_rows": len(records), "excluded_rows": exclusions,
        "controls": list(TARGETS), "observation_order": list(FEATURES), "engine_type_order": list(ENGINE_TYPES),
        "action_rule": {"moves": HORIZON, "normalized_step": STEP, "normalized_limit": LIMIT},
        "reward": "Terminal negative mean squared log-geometry error over the observed dimensions, standardized on training rows.",
        "normalization": norm, "split_seed": SPLIT_SEED,
        "partitions": {
            k: {"rows": sorted(r["row"] for r in v), "manufacturer_groups": sorted({r["group"] for r in v}),
                "span_labels": sum(r["values"][0] is not None for r in v),
                "area_labels": sum(r["values"][1] is not None for r in v)}
            for k, v in splits.items()
        },
        "algorithm": "Project NumPy REINFORCE, Gaussian exploration with running baseline",
        "training_runs": attempts, "chosen_validation_seed": chosen["seed"], "weights": chosen["weights"],
        "ridge_weights": ridge.tolist(),
        "held_out": {"reinforce": rl_test, "ridge": ridge_test, "constant": constant_test},
        "held_out_rl_predictions": rl_receipts, "held_out_ridge_predictions": ridge_receipts,
        "ridge_validation": ridge_validation,
        "validation_preference": "reinforce" if chosen["validation"][metric] < ridge_validation[metric] else "ridge",
        "native_calls": 0,
        "eligible_for_aircraft_fuel_training": False,
    }
    output = ROOT / "artifacts" / "catalog_training" / (name + ".json")
    save(output, report)
    return output, report
