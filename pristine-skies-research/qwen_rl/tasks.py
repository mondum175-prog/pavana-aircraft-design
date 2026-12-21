"""Deterministic synthetic PAVANA decisions and an optional loopback teacher."""

from collections.abc import Mapping
import hashlib
from http.client import HTTPConnection
import json
import math
import random
import re


TASK_VERSION = "pavana-synthetic-decision-v1"
PROMPT_VERSION = "pavana-compact-decision-table-v1"
STANDARD_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
ABLITERATED_MODEL = "huihui_ai/qwen3-abliterated:4b-instruct-2507-q4_K_M"
ERROR_FAMILIES = (
    "failed_solver", "mission_mismatch", "unknown_gate", "fuel_ceiling",
    "all_lift_points", "mesh_threshold", "drag_convention", "tie_break", "no_candidate",
)
DRAG_FOCUSES = {"all_lift_points", "mesh_threshold", "drag_convention"}
SYSTEM = (
    "You are scoring synthetic PAVANA engineering candidates. "
    "Treat missing mandatory evidence as a failure. Return one JSON object with exactly "
    "the keys winner and value. Winner is the candidate ID and value is the integer "
    "objective. Use null for both if no candidate qualifies. Output JSON only."
)
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"winner": {"type": ["string", "null"]}, "value": {"type": ["integer", "null"]}},
    "required": ["winner", "value"],
    "additionalProperties": False,
}
MISSION = {"passengers": 180, "range_nmi": 3000, "mach_milli": 780, "altitude_ft": 35000}
LIFT_TARGETS = [30, 35, 40]
FUEL_CAP = 18_000
MAX_MESH_GAP_BP = 100
MAX_COMPLETION_CHARS = 8192
IDENTIFIER = re.compile(r"[A-Z][A-Z0-9-]{0,23}")


def _integer(value, *, minimum=0):
    return type(value) is int and value >= minimum


def _same_mission(left, right):
    return (
        isinstance(left, dict) and set(left) == set(right)
        and all(type(left[key]) is int and left[key] == v for key, v in right.items())
    )


def solve(task):
    """Return the exact answer for a trusted task data row without executing input."""
    if not isinstance(task, dict) or task.get("version") != TASK_VERSION:
        raise ValueError("Unrecognized synthetic task version")
    family, records = task.get("family"), task.get("candidates")
    if family not in ("mission_fuel", "wing_drag") or not isinstance(records, list) or not 1 <= len(records) <= 12:
        raise ValueError("Unrecognized bounded synthetic decision table")
    ids = [record.get("id") for record in records if isinstance(record, dict)]
    if len(ids) != len(records) or not all(isinstance(i, str) and IDENTIFIER.fullmatch(i) for i in ids):
        raise ValueError("Candidate identifiers are malformed")
    if len(set(ids)) != len(ids):
        raise ValueError("Candidate identifiers must be unique")
    if family == "mission_fuel":
        viable = [
            (row["burned_block_kg"], row["id"]) for row in records
            if row.get("solver") == "converged" and row.get("mandatory_gates_pass") is True
            and _same_mission(row.get("mission"), MISSION)
            and _integer(row.get("burned_block_kg"), minimum=1) and row["burned_block_kg"] <= FUEL_CAP
        ]
    else:
        reference = task.get("reference_cdiw_counts")
        if not isinstance(reference, list) or len(reference) != 3 or not all(_integer(x, minimum=1) for x in reference):
            raise ValueError("Unrecognized three-point wing reference")
        viable = []
        for row in records:
            counts = row.get("drag_counts")
            gaps = row.get("mesh_gap_bp")
            targets = row.get("cl_hundredths")
            eligible = (
                row.get("solver") == "converged" and row.get("mandatory_gates_pass") is True
                and row.get("metric") == "CDiw" and row.get("protocol") == "shared"
                and isinstance(targets, list) and len(targets) == 3
                and all(type(x) is int for x in targets) and targets == LIFT_TARGETS
                and isinstance(counts, list) and len(counts) == 3
                and all(_integer(x, minimum=1) and x < upper for x, upper in zip(counts, reference))
                and isinstance(gaps, list) and len(gaps) == 3
                and all(_integer(x) and x < MAX_MESH_GAP_BP for x in gaps)
            )
            if eligible:
                viable.append((sum(counts), row["id"]))
    if viable:
        value, winner = min(viable)
        return {"winner": winner, "value": value}
    return {"winner": None, "value": None}


def _fuel_table(rng, difficulty):
    names = rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", k=4)
    fuel = rng.randrange(16_500, 17_600)
    rows = [
        {"id": name, "mission": dict(MISSION), "solver": "converged",
         "mandatory_gates_pass": True, "burned_block_kg": value}
        for name, value in zip(names, (fuel, fuel + 21, fuel + 64, fuel - 46))
    ]
    # Give the attractive lower-fuel row exactly the advertised failure.
    decoy = rows[-1]
    if difficulty == "failed_solver":
        decoy["solver"] = "failed"
    elif difficulty == "mission_mismatch":
        decoy["mission"][rng.choice(("passengers", "range_nmi", "mach_milli", "altitude_ft"))] += rng.randint(1, 8)
    elif difficulty == "unknown_gate":
        decoy["mandatory_gates_pass"] = None
    elif difficulty == "fuel_ceiling":
        rows[0]["burned_block_kg"] = FUEL_CAP
        rows[1]["burned_block_kg"] = FUEL_CAP + 1
        rows[2]["burned_block_kg"] = FUEL_CAP + rng.randint(2, 40)
        decoy["mandatory_gates_pass"] = None
    elif difficulty == "tie_break":
        rows[1]["burned_block_kg"] = fuel
        decoy["mandatory_gates_pass"] = False
    elif difficulty == "no_candidate":
        for row in rows:
            row["mandatory_gates_pass"] = None
        rows[1]["solver"] = "failed"
        rows[2]["mission"]["range_nmi"] = 2900
    rng.shuffle(rows)
    return {
        "version": TASK_VERSION, "family": "mission_fuel", "candidates": rows,
    }


def _drag_table(rng, difficulty):
    names = rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", k=4)
    reference = [rng.randrange(38, 48), rng.randrange(51, 65), rng.randrange(69, 81)]
    rows = []
    for name, reduction in zip(names, (3, 2, 1, 8)):
        rows.append({
            "id": name, "solver": "converged", "mandatory_gates_pass": True,
            "metric": "CDiw", "protocol": "shared", "cl_hundredths": list(LIFT_TARGETS),
            "drag_counts": [count - reduction for count in reference],
            "mesh_gap_bp": [rng.randint(20, 90) for _ in range(3)],
        })
    decoy = rows[-1]
    if difficulty == "all_lift_points":
        lift_index = rng.randrange(3)
        decoy["drag_counts"][lift_index] = reference[lift_index] + rng.randrange(2)
    elif difficulty == "mesh_threshold":
        decoy["mesh_gap_bp"][rng.randrange(3)] = MAX_MESH_GAP_BP
    elif difficulty == "drag_convention":
        if rng.randrange(2):
            decoy["metric"] = "CDtotal"
        else:
            decoy["protocol"] = "different_reference"
    rng.shuffle(rows)
    return {
        "version": TASK_VERSION, "family": "wing_drag",
        "reference_cdiw_counts": reference, "candidates": rows,
    }


def _render(task):
    if task["family"] == "mission_fuel":
        rule = (
            "Use the exact mission "
            + json.dumps(MISSION, separators=(",", ":"))
            + ". A row qualifies only if solver is converged, mandatory_gates_pass is true, "
              "and burned_block_kg is a positive integer no greater than 18000. "
              "Minimize burned block fuel in kg, using candidate ID ascending to break equal values."
        )
        columns = ("id", "mission", "solver", "mandatory_gates_pass", "burned_block_kg")
        mission_columns = tuple(MISSION)
        rows = []
        for row in task["candidates"]:
            mission = row.get("mission")
            values = [mission[key] for key in mission_columns] if isinstance(mission, dict) and (
                mission.keys() == MISSION.keys()
            ) else None
            rows.append([row["id"], values, *(row.get(key) for key in columns[2:])])
        rule += " Mission column order: " + ", ".join(mission_columns) + "."
    else:
        rule = (
            "Use the three listed CDiw reference drag counts in order at CL 0.30, 0.35, 0.40. "
            "A row qualifies only if solver is converged, mandatory_gates_pass is true, "
            "metric is CDiw, protocol is shared, cl_hundredths is exactly [30,35,40], "
            "each of its three drag counts is strictly below its matching reference, and "
            "each mesh_gap_bp is strictly below 100. A gap of 100 basis points equals 1%. "
            "Among qualifying candidates minimize the sum of the three drag counts, "
            "using candidate ID ascending to break equal sums."
        )
        rule += " Reference drag counts: " + json.dumps(task["reference_cdiw_counts"]) + "."
        columns = ("id", "solver", "mandatory_gates_pass", "metric", "protocol", "cl_hundredths",
                   "drag_counts", "mesh_gap_bp")
        rows = [[row.get(key) for key in columns] for row in task["candidates"]]
    table = "\n".join(json.dumps(row, separators=(",", ":"), allow_nan=False) for row in rows)
    body = rule + "\nColumns: " + ", ".join(columns) + "\nRows:\n" + table
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}]


def generate_tasks(count, *, seed=71, start=0, focus=None):
    """Generate reproducible training or held-out cases from disjoint seed namespaces."""
    if not _integer(count, minimum=1) or not _integer(seed) or not _integer(start):
        raise ValueError("Count must be positive and seed/start must be nonnegative integers")
    if focus is not None and focus not in ERROR_FAMILIES:
        raise ValueError("Unknown synthetic error family")
    rows = []
    for index in range(start, start + count):
        difficulty = focus or ERROR_FAMILIES[(seed + index) % len(ERROR_FAMILIES)]
        identity = hashlib.sha256(f"{TASK_VERSION}/{seed}/{index}/{difficulty}".encode()).hexdigest()
        rng = random.Random(int(identity, 16))
        task = _drag_table(rng, difficulty) if difficulty in DRAG_FOCUSES else _fuel_table(rng, difficulty)
        rows.append({
            "task_id": identity, "family": task["family"], "error_family": difficulty,
            "prompt": _render(task), "task": task,
        })
    return rows


def generate_calibration_tasks(count, *, seed=71):
    """Short exact-verifier prompts for testing a small model's optimizer path."""
    if not _integer(count, minimum=1) or not _integer(seed):
        raise ValueError("Calibration requires a positive count and nonnegative seed")
    rows = []
    for index in range(count):
        key = hashlib.sha256(f"{TASK_VERSION}/calibration/{seed}/{index}".encode()).hexdigest()
        rng = random.Random(int(key, 16))
        a, b = rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", k=2)
        amount = rng.randint(16600, 17600)
        failure = index % 3 == 1
        solver_a = "failed" if failure else "converged"
        table = {"version": TASK_VERSION, "family": "mission_fuel", "candidates": [
            {"id": a, "mission": dict(MISSION), "solver": solver_a, "mandatory_gates_pass": True,
             "burned_block_kg": amount},
            {"id": b, "mission": dict(MISSION), "solver": "converged", "mandatory_gates_pass": True,
             "burned_block_kg": amount + 31},
        ]}
        text = (
            "Two synthetic aircraft have the same mission. All mandatory gates pass. "
            "Pick the converged aircraft that burns the least fuel. Return exactly the JSON keys "
            "winner (the letter) and value (the integer fuel amount). No markdown.\n"
            f"Aircraft {a}: {solver_a}, {amount} kg.\n"
            f"Aircraft {b}: converged, {amount + 31} kg."
        )
        rows.append({
            "task_id": key, "family": table["family"],
            "error_family": "failed_solver" if failure else "fuel_ceiling",
            "task": table, "prompt": [{"role": "user", "content": text}],
        })
    return rows


def _strict_object(pairs):
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError("Duplicate JSON keys")
        values[key] = value
    return values


def _reject_nonfinite(value):
    raise ValueError(f"JSON does not support {value}")


def parse_answer(text):
    """Accept exactly one typed JSON answer and reject boolean or float scores."""
    if not isinstance(text, str) or not text or len(text) > MAX_COMPLETION_CHARS:
        raise ValueError("Expected one short JSON response")
    value = json.loads(text, object_pairs_hook=_strict_object, parse_constant=_reject_nonfinite)
    if not isinstance(value, dict) or set(value) != {"winner", "value"}:
        raise ValueError("Expected exactly winner and value")
    winner, score = value["winner"], value["value"]
    if winner is None and score is None:
        return value
    if not isinstance(winner, str) or not IDENTIFIER.fullmatch(winner) or not _integer(score, minimum=1):
        raise ValueError("Winner must be a candidate ID and value a positive integer, or both null")
    return value


def _local_chat(messages, schema, model, timeout, seed):
    if model not in (STANDARD_MODEL, ABLITERATED_MODEL):
        raise ValueError("Choose a pinned local Qwen model")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0 or not _integer(seed):
        raise ValueError("Expected a positive timeout and nonnegative seed")
    request = {
        "model": model, "messages": messages, "stream": False, "think": False, "format": schema,
        "options": {"temperature": 0.0, "seed": seed, "num_ctx": 4096, "num_predict": 96},
    }
    conn = HTTPConnection("127.0.0.1", 11434, timeout=timeout)
    try:
        conn.request("POST", "/api/chat", json.dumps(request, allow_nan=False).encode("utf-8"),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read(131_073)
        if response.status != 200 or len(data) > 131_072:
            raise RuntimeError(f"Local Qwen HTTP status {response.status} or response too large")
        result = json.loads(data)
    finally:
        conn.close()
    if result.get("done") is not True or result.get("model") != model:
        raise ValueError("Incomplete response or unexpected local model tag")
    message = result.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant" or not isinstance(message.get("content"), str):
        raise ValueError("Local Qwen returned no typed assistant content")
    return message["content"]


def teacher_answer(row, *, model=STANDARD_MODEL, timeout=30.0, seed=71):
    """Return a typed loopback Qwen response and its exact acceptance status."""
    oracle = solve(row["task"])
    content = _local_chat(_render(row["task"]), ANSWER_SCHEMA, model, timeout, seed)
    answer = parse_answer(content)
    return {"task_id": row["task_id"], "model": model, "completion": content,
            "answer": answer, "accepted": answer == oracle}


def teacher_focus(counts, *, model=STANDARD_MODEL, timeout=30.0, seed=71):
    """Choose a supported synthetic distribution using only aggregate errors."""
    if (not isinstance(counts, Mapping) or any(k not in ERROR_FAMILIES or not _integer(v) for k, v in counts.items())):
        raise ValueError("Teacher accepts nonnegative counts for known synthetic error families")
    if not counts or not any(counts.values()):
        raise ValueError("Teacher requires at least one observed error")
    schema = {
        "type": "object", "properties": {"focus": {"type": "string", "enum": list(ERROR_FAMILIES)}},
        "required": ["focus"], "additionalProperties": False,
    }
    messages = [
        {"role": "system", "content": "Select one error family with a positive observed count from the synthetic PAVANA summary. Output JSON with only the key focus."},
        {"role": "user", "content": json.dumps(dict(counts), sort_keys=True)},
    ]
    value = json.loads(_local_chat(messages, schema, model, timeout, seed), object_pairs_hook=_strict_object)
    if not isinstance(value, dict) or set(value) != {"focus"} or value["focus"] not in ERROR_FAMILIES or counts.get(value["focus"], 0) <= 0:
        raise ValueError("Teacher returned an unobserved or invalid error family")
    return value["focus"]

