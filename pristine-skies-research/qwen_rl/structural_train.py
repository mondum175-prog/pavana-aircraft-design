"""Train local Qwen on verified civil-airframe beam sizing decisions."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from ps.core import save
from .structural_data import load_structural_corpus
from .train import LORA_TARGETS


VERSION = "pavana-qwen-structural-ranking-v1"
ALLOYS = ("6061-T6", "7075-T6")
ACTIONS = ("A", "B", "C", "D", "X")
MATERIAL, WIDTH_SHARE, DEPTH_SHARE, WALL = np.asarray(list(product(
    (0, 1), (65, 80, 100), (65, 80, 100), range(4, 33),
)), dtype=np.int32).T
DENSITY = np.asarray([2720., 2800.])[MATERIAL]
MODULUS = np.asarray([68.3e9, 71e9])[MATERIAL]
YIELD = np.asarray([262e6, 475e6])[MATERIAL]
SYSTEM = (
    "You select lightweight aluminum beam designs for preliminary aerospace engineering. "
    "Shape validity must be yes and all three utilization ratios must be at most 1. "
    "Select the lowest mass option that meets all limits, or X if none meets them. "
    "Use one letter A, B, C, D, or X."
)


@dataclass(frozen=True)
class Decision:
    key: str
    prompt: str
    target: int
    feasible: tuple
    optimal: tuple
    rewards: tuple
    regret: tuple
    options: tuple
    no_grid_solution: bool


def make_decision(case):
    """Build independently scored options around a verified grid optimum."""
    length = case["span_mm"] * .001
    load = case["force_n"]
    at_tip = case["support"] == "cantilever"
    width_mm = case["max_width_mm"] * WIDTH_SHARE // 100
    depth_mm = case["max_height_mm"] * DEPTH_SHARE // 100
    bw, dh, tw = width_mm * .001, depth_mm * .001, WALL * .00025
    core_b, core_h = bw - 2*tw, dh - 2*tw
    area = bw * dh - core_b * core_h
    inertia = (bw * dh**3 - core_b * core_h**3) / 12
    mass = length * area * DENSITY
    bending = load * length * (1. if at_tip else .25) * dh / (2*inertia)
    first_moment = (bw * dh**2 - core_b * core_h**2) / 8
    tau = load * (1. if at_tip else .5) * first_moment / (inertia * 2*tw)
    vm = np.sqrt(bending**2 + 3*tau**2)
    local_buckling = 4*np.pi**2*MODULUS/(12*(1 - .33**2)) * (tw/np.maximum(core_b, core_h))**2
    displacement = load * length**3 / ((3. if at_tip else 48.) * MODULUS * inertia)
    utilization = np.stack((
        1.5*vm/YIELD, 1.5*bending/local_buckling, displacement*case["deflection_divisor"]/length,
    ), axis=-1)
    shape_ok = (core_b > 0) & (core_h > 0) & (length >= 8*np.maximum(bw, dh))
    passes = shape_ok & np.all(utilization <= 1., axis=1)
    no_grid_solution = not np.any(passes)
    if no_grid_solution != (case["status"] == "no_feasible_grid_choice"):
        raise ValueError(f"Release case {case['case_key']} disagrees with the structural verifier")
    rng = np.random.default_rng(int(case["case_key"][:16], 16))
    max_use = np.max(utilization, axis=-1)
    picked = []
    best_mass = math.inf
    eligible = np.flatnonzero(passes)
    if not no_grid_solution:
        best = eligible[np.argmin(mass[eligible])]
        best_mass = float(mass[best])
        if not math.isclose(best_mass, case["mass_kg"], rel_tol=1e-10):
            raise ValueError(f"Release case {case['case_key']} has an inconsistent optimum")
        picked.append(int(best))
        higher = eligible[mass[eligible] > best_mass * (1 + 1e-9)]
        if len(higher):
            picked.append(int(higher[np.argmin(mass[higher])]))
    failed = np.flatnonzero(shape_ok & ~passes)
    if len(failed):
        nearest = failed[np.argsort(max_use[failed])[: min(6, len(failed))]]
        lighter = nearest[mass[nearest] < best_mass]
        picked.append(int(rng.choice(lighter if len(lighter) else nearest)))
    remaining = np.setdiff1d(np.flatnonzero(shape_ok), picked)
    if len(remaining) < 4 - len(picked):
        remaining = np.setdiff1d(np.arange(len(MATERIAL)), picked)
    picked.extend(int(index) for index in rng.choice(remaining, size=4-len(picked), replace=False))
    rng.shuffle(picked)
    options, feasible, optimal, rewards, regret = [], [], [], [], []
    lines = [
        f"{case['support']}, span {case['span_mm']} mm, load {load} N, "
        f"envelope {case['max_width_mm']}x{case['max_height_mm']} mm, deflection limit span/{case['deflection_divisor']}.",
        "Columns: choice alloy width_mm depth_mm wall_mm mass_kg yield_ratio buckling_ratio deflection_ratio shape_ok screen",
    ]
    for letter, index in zip(ACTIONS[:-1], picked, strict=True):
        good = bool(passes[index])
        ratio = float((mass[index] - best_mass) / best_mass) if good else None
        wins = good and math.isclose(mass[index], best_mass, rel_tol=1e-9)
        fields = {
            "choice": letter, "alloy": ALLOYS[MATERIAL[index]], "width_mm": int(width_mm[index]),
            "depth_mm": int(depth_mm[index]), "wall_mm": float(WALL[index]/4),
            "mass_kg": float(mass[index]), "yield_ratio": float(utilization[index, 0]),
            "buckling_ratio": float(utilization[index, 1]), "deflection_ratio": float(utilization[index, 2]),
            "shape_ok": bool(shape_ok[index]), "passes_model": good,
        }
        options.append(fields)
        lines.append(
            f"{letter} {fields['alloy']} {fields['width_mm']} {fields['depth_mm']} {fields['wall_mm']:g} "
            f"{fields['mass_kg']:.8g} {fields['yield_ratio']:.8g} {fields['buckling_ratio']:.8g} "
            f"{fields['deflection_ratio']:.8g} {'yes' if fields['shape_ok'] else 'no'} "
            f"{'PASS' if good else 'FAIL'}"
        )
        feasible.append(good)
        optimal.append(wins)
        rewards.append(max(.2, 1 - 2 * max(0., ratio)) if good else -1.)
        regret.append(ratio)
    feasible.append(no_grid_solution)
    optimal.append(no_grid_solution)
    rewards.append(1. if no_grid_solution else -.3)
    regret.append(None)
    target = optimal.index(True)
    return Decision(
        case["case_key"], "\n".join(lines), target, tuple(feasible), tuple(optimal),
        tuple(rewards), tuple(regret), tuple(options), no_grid_solution,
    )


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def holdout(corpus, path, count):
    rows = {row["case_key"]: row for row in corpus.heldout}
    if path.exists():
        selection = json.loads(path.read_text(encoding="utf-8"))
        keys = selection["keys"]
        if (
            selection["format"] != VERSION or selection["sha256"] != digest(keys)
            or len(set(keys)) != len(keys) or not keys or any(key not in rows for key in keys)
        ):
            raise ValueError("Fixed benchmark is invalid or a previously pinned holdout case is missing")
    else:
        # Only the first accession can define this fixed benchmark.
        origin = corpus.releases[0]["sha256"]
        groups = {}
        for key in sorted(rows):
            row = rows[key]
            if row["release_sha256"] == origin:
                groups.setdefault((row["support"], row["status"]), []).append(key)
        if not groups:
            raise ValueError("The initial release supplies no held-out cases")
        selected = [keys for _, keys in sorted(groups.items())]
        keys = []
        for index in range(max(map(len, selected))):
            keys.extend(group[index] for group in selected if index < len(group))
            if len(keys) >= count:
                break
        keys = keys[:count]
        selection = {"format": VERSION, "keys": keys, "sha256": digest(keys), "release_sha256": origin}
        path.parent.mkdir(parents=True, exist_ok=True)
        save(path, selection)
    return [rows[key] for key in keys], selection["sha256"]


def select_training(corpus, budget, round_index, seed):
    latest = corpus.releases[-1]["sha256"]
    groups = ([], [])
    for row in corpus.train:
        groups[int(row["release_sha256"] == latest)].append(row)
    base, fresh = groups
    fresh_budget = min(len(fresh), budget // 3 if base else budget)
    base_budget = min(len(base), budget - fresh_budget)
    fresh_budget = min(len(fresh), budget - base_budget)
    chosen = []
    for rows, items in ((base, base_budget), (fresh, fresh_budget)):
        if not items:
            continue
        rows.sort(key=lambda item: item["case_key"])
        start = round_index * items % len(rows)
        chosen.extend(rows[(start + offset) % len(rows)] for offset in range(items))
    rng = np.random.default_rng(seed)
    rng.shuffle(chosen)
    return chosen


def encode(tokenizer, trials):
    prompts = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": item.prompt}]
               for item in trials]
    return [tokenizer.apply_chat_template(
        prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    ) for prompt in prompts]


def score_batch(model, tokenizer, token_ids, messages, torch):
    tokens = tokenizer(
        messages, padding=True, pad_to_multiple_of=8, return_tensors="pt",
        add_special_tokens=False, return_token_type_ids=False,
    ).to("cuda")
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(**tokens, logits_to_keep=1, use_cache=False).logits
    return logits[:, -1, :].index_select(-1, token_ids).float()


def predict(model, tok, ids, text, batch, torch):
    model.eval()
    choices = []
    with torch.inference_mode():
        for start in range(0, len(text), batch):
            scores = score_batch(model, tok, ids, text[start:start+batch], torch)
            choices.extend(scores.argmax(dim=1).cpu().tolist())
    return choices


def metrics(trials, choices):
    results = [(trial, selection) for trial, selection in zip(trials, choices, strict=True)]
    regrets = [trial.regret[i] for trial, i in results if trial.regret[i] is not None]
    return {
        "cases": len(results),
        "valid_decisions": sum(trial.feasible[i] for trial, i in results),
        "optimal_decisions": sum(trial.optimal[i] for trial, i in results),
        "feasible_design_proposals": sum(i < 4 and trial.feasible[i] for trial, i in results),
        "minimum_mass_design_proposals": sum(i < 4 and trial.optimal[i] for trial, i in results),
        "unsafe_design_proposals": sum(i < 4 and not trial.feasible[i] for trial, i in results),
        "unnecessary_abstentions": sum(i == 4 and not trial.no_grid_solution for trial, i in results),
        "correct_abstentions": sum(i == 4 and trial.no_grid_solution for trial, i in results),
        "mean_exact_reward": sum(trial.rewards[i] for trial, i in results) / len(results),
        "mean_mass_regret_for_feasible_proposals": sum(regrets)/len(regrets) if regrets else None,
    }


def acceptance(baseline, candidate):
    # Keep unsafe-design proposals as the first gate and compare every round
    # against the same champion on the same frozen cases.
    no_more_unsafe = candidate["unsafe_design_proposals"] <= baseline["unsafe_design_proposals"]
    no_fewer_valid = (
        candidate["valid_decisions"] >= baseline["valid_decisions"]
        and candidate["feasible_design_proposals"] >= baseline["feasible_design_proposals"]
        and candidate["minimum_mass_design_proposals"] >= baseline["minimum_mass_design_proposals"]
    )
    useful_gain = (
        candidate["unsafe_design_proposals"] < baseline["unsafe_design_proposals"]
        or candidate["optimal_decisions"] >= baseline["optimal_decisions"] + 3
    )
    return no_more_unsafe and no_fewer_valid and useful_gain


def train(args):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA device with bfloat16 is required by the structural training profile")
    if not args.model.is_dir():
        raise ValueError("Supply the path to the verified local Qwen model snapshot")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Each training cycle needs its own output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    corpus = load_structural_corpus(args.data_root)
    train_rows = select_training(corpus, args.steps*args.batch_size, args.round_index, args.seed)
    holdout_rows, benchmark_sha = holdout(corpus, args.benchmark, args.holdout_size)
    if not train_rows or {row["case_key"] for row in train_rows} & {row["case_key"] for row in holdout_rows}:
        raise ValueError("The training cycle has no disjoint verified rows")
    trials = [make_decision(row) for row in train_rows]
    evaluation = [make_decision(row) for row in holdout_rows]
    counts = Counter(row["release_sha256"] for row in train_rows)
    print(json.dumps({"event": "corpus_ready", "training": len(trials), "heldout": len(evaluation),
                      "training_by_release": dict(counts)}, sort_keys=True), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, padding_side="left", local_files_only=True, trust_remote_code=False,
    )
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    choices = [tokenizer.encode(letter, add_special_tokens=False) for letter in ACTIONS]
    if not all(len(choice) == 1 for choice in choices) or len({choice[0] for choice in choices}) != len(ACTIONS):
        raise ValueError("The source tokenizer must encode each structural action as a distinct token")
    token_ids = torch.tensor([choice[0] for choice in choices], device="cuda")
    source = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
        trust_remote_code=False, local_files_only=True,
    ).to("cuda")
    if args.adapter:
        model = PeftModel.from_pretrained(source, args.adapter, is_trainable=True)
    else:
        model = get_peft_model(source, LoraConfig(
            task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.,
            target_modules=list(LORA_TARGETS), bias="none",
        ))
    eval_text = encode(tokenizer, evaluation)
    if args.baseline_adapter:
        model.load_adapter(args.baseline_adapter, adapter_name="previous_champion", is_trainable=False)
        model.set_adapter("previous_champion")
        previous = predict(model, tokenizer, token_ids, eval_text, args.batch_size, torch)
        model.set_adapter("default")
        model.delete_adapter("previous_champion")
    else:
        with model.disable_adapter():
            previous = predict(model, tokenizer, token_ids, eval_text, args.batch_size, torch)
    baseline = metrics(evaluation, previous)
    trainable = [p for p in model.parameters() if p.requires_grad]
    adapter_probes = [p for name, p in model.named_parameters() if p.requires_grad and ".lora_B." in name]
    if not trainable or not adapter_probes:
        raise RuntimeError("No trainable Qwen adapter projections were loaded")
    before = [p.detach().float().cpu().clone() for p in adapter_probes]
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, fused=True)
    if args.adapter and (args.adapter / "optimizer.pt").is_file():
        optimizer.load_state_dict(torch.load(args.adapter / "optimizer.pt", map_location="cpu", weights_only=True))
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate
    prompts = encode(tokenizer, trials)
    step_log = args.output / "steps.jsonl"
    model.train()
    optimizer_steps = 0
    for start in range(0, len(trials), args.batch_size):
        batch = trials[start:start+args.batch_size]
        targets = torch.tensor([item.target for item in batch], device="cuda")
        exact_rewards = torch.tensor([item.rewards for item in batch], dtype=torch.float32, device="cuda")
        logits = score_batch(model, tokenizer, token_ids, prompts[start:start+args.batch_size], torch)
        imitation = torch.nn.functional.cross_entropy(logits, targets)
        expected_reward = (logits.softmax(dim=-1) * exact_rewards).sum(dim=-1).mean()
        loss = imitation - .25 * expected_reward
        if not torch.isfinite(loss).item():
            raise RuntimeError("The Qwen training objective became nonfinite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
        optimizer.step()
        optimizer_steps += 1
        with step_log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "step": optimizer_steps, "cases": len(batch), "loss": float(loss.detach()),
                "expected_exact_reward": float(expected_reward.detach()), "gradient_norm": float(grad_norm),
            }, allow_nan=False) + "\n")
    updated = max(float((old - new.detach().float().cpu()).abs().max())
                  for old, new in zip(before, adapter_probes, strict=True))
    if not math.isfinite(updated) or updated <= 0:
        raise RuntimeError("The structural training cycle did not change an adapter weight")
    choices = predict(model, tokenizer, token_ids, eval_text, args.batch_size, torch)
    candidate = metrics(evaluation, choices)
    improve = acceptance(baseline, candidate)
    adapter_path = args.output / "adapter"
    model.save_pretrained(adapter_path, selected_adapters=["default"], safe_serialization=True)
    torch.save(optimizer.state_dict(), adapter_path / "optimizer.pt")
    predictions = [{
        "case_key": trial.key, "previous": ACTIONS[prev], "selected": ACTIONS[act],
        "passes_model": trial.feasible[act], "minimum_mass_decision": trial.optimal[act],
        "mass_regret": trial.regret[act], "eligible_grid_solution_exists": not trial.no_grid_solution,
        "design": trial.options[act] if act < 4 else None,
    } for trial, prev, act in zip(evaluation, previous, choices, strict=True)]
    save(args.output / "heldout_predictions.json", predictions)
    save(args.output / "optimized_examples.json", [
        item for item in predictions
        if item["design"] is not None and item["passes_model"] and item["minimum_mass_decision"]
    ][:12])
    save(args.output / "training_cases.json", [row["case_key"] for row in train_rows])
    report = {
        "training_verified": True, "promote": improve, "accepted": improve, "method": VERSION,
        "scope": "Analytical structural decision ranking. Feasibility follows the declared beam grid and exact screens.",
        "model": str(args.model.resolve()),
        "base_adapter": str(args.adapter.resolve()) if args.adapter else None,
        "baseline_adapter": str(args.baseline_adapter.resolve()) if args.baseline_adapter else None,
        "adapter_path": str(adapter_path.resolve()), "max_lora_weight_change": updated,
        "optimizer_steps": optimizer_steps, "training_cases": len(trials),
        "dataset_revision": digest([item["sha256"] for item in corpus.releases]),
        "validated_releases": corpus.releases, "rejected_releases": corpus.rejected,
        "training_by_release": dict(counts), "benchmark_sha256": benchmark_sha,
        "heldout_baseline": baseline, "heldout_candidate": candidate,
        "wall_seconds": time.perf_counter() - started,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    save(args.output / "run_report.json", report)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, action="append")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--baseline-adapter", type=Path)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--round-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--holdout-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.holdout_size) < 1 or args.seed < 0 or args.round_index < 0:
        parser.error("Steps, batch and holdout sizes must be positive and the round and seed nonnegative")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be positive and finite")
    train(args)


if __name__ == "__main__":
    main()
