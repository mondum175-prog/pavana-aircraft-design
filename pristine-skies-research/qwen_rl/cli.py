"""PAVANA's local Qwen learning commands and deterministic rollout receipts."""

import argparse
from collections import Counter
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
import time

from ps.core import save
from .curriculum import GoldilocksCurriculum
from .rewards import RewardPool
from .tasks import (
    ERROR_FAMILIES, PROMPT_VERSION, generate_calibration_tasks, generate_tasks, teacher_answer, teacher_focus,
)
from .train import BACKENDS, TrainingOptions, train_grpo


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "qwen_rl.yaml"
SYNTHETIC = "Synthetic engineering decision tasks. No VSPAERO or aircraft feasibility evidence."


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def task_digest(row):
    task = row["task"]
    return digest({**task, "candidates": sorted(task["candidates"], key=lambda item: item["id"])})


def read_config(path, profile):
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("Expected version 1 of the Qwen RL configuration")
    contents = data["profiles"][profile]
    if not isinstance(contents, dict) or set(contents) != {"training", "data", "curriculum", "reward"}:
        raise ValueError("Each profile needs training, data, curriculum and reward mappings")
    return contents


def write_jsonl(path, records, mode="w"):
    with path.open(mode, encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False, ensure_ascii=False) + "\n")


class RewardTrace:
    """Keep deterministic labels, fitness groups and wall-clock reward timing."""

    __name__ = "pavana_exact_reward"

    def __init__(self, pool, curriculum, directory, training, heldout, generations):
        self.pool = pool
        self.curriculum = curriculum
        self.directory = directory
        self.rows = {record["task_id"]: record for record in training + heldout}
        self.train_ids = {record["task_id"] for record in training}
        self.generations = generations
        self.counts = Counter()
        self.calls = 0
        self.reward_seconds = 0.0

    def __call__(self, completions, task_id, completion_ids=None, **unused):
        if len(completions) != len(task_id):
            raise ValueError("Rollout completions and verifier task IDs do not align")
        rows = [self.rows[key] for key in task_id]
        cases = [(row, answer) for row, answer in zip(rows, completions, strict=True)]
        before = time.perf_counter()
        results = self.pool.grade(cases)
        elapsed = time.perf_counter() - before
        if len(results) != len(rows) or any(type(row["reward"]) is not float or row["reward"] not in (0., 1.)
                                           for row in results):
            raise ValueError("The deterministic verifier must return exactly one binary score per rollout")
        self.reward_seconds += elapsed
        self.calls += 1
        tokens = [len(ids) for ids in completion_ids] if completion_ids is not None else None
        values = [int(item["reward"]) for item in results]
        modes = {key in self.train_ids for key in task_id}
        if len(modes) != 1:
            raise ValueError("Training and holdout rows were mixed in one reward call")
        training = modes == {True}
        if training:
            if len(task_id) % self.generations:
                raise ValueError("Reward batch does not contain whole prompt groups")
            for i in range(0, len(task_id), self.generations):
                group = slice(i, i + self.generations)
                if len(set(task_id[group])) != 1:
                    raise ValueError("GRPO prompt IDs are misaligned within a reward group")
                self.curriculum.observe(
                    task_id[i], values[group], tokens[group] if tokens is not None else None,
                    group_id=f"reward-{self.calls:08d}-{i // self.generations:05d}",
                )
            self.counts["training_completions"] += len(values)
            self.counts["training_passes"] += sum(values)
            if tokens is not None:
                self.counts["completion_tokens"] += sum(tokens)
        else:
            self.counts["eval_completions"] += len(values)
            self.counts["eval_passes"] += sum(values)

        write_jsonl(self.directory / "rewards.jsonl", (
            {
                "call": self.calls, "training": training, "task_id": row["task_id"],
                "family": row["family"], "error_family": row["error_family"],
                "completion_tokens": tokens[i] if tokens is not None else None,
                **result,
            } for i, (row, result) in enumerate(zip(rows, results, strict=True))
        ), "a")
        return values

    def summary(self):
        return {"calls": self.calls, "reward_wall_s": self.reward_seconds, **self.counts}


def run_training(args):
    command_started = time.perf_counter()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from datasets import Dataset
    import torch

    torch.set_num_threads(2)
    contents = read_config(args.config, args.profile)
    updates = {key: getattr(args, key) for key in (
        "backend", "attn_implementation", "quantization", "max_steps", "max_completion_length",
        "padding_free_policy_scoring", "per_device_train_batch_size", "gradient_accumulation_steps",
        "generation_batch_size", "num_iterations", "vllm_gpu_memory_utilization",
    ) if getattr(args, key) is not None}
    training = {**contents["training"], **updates}
    if args.model:
        training["model_name_or_path"] = args.model
    if args.allow_download:
        training["local_files_only"] = False
    if args.use_cpu:
        training.update(use_cpu=True, bf16=False)
    if args.seed is not None:
        training["seed"] = args.seed
    known = {field.name for field in fields(TrainingOptions)} - {"output_dir"}
    if not training.keys() <= known:
        raise ValueError(f"Unknown training options: {sorted(training.keys() - known)}")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new output folder for each training run")
    options = TrainingOptions(output_dir=output, **training)
    config_data = contents["data"]
    make_rows = generate_calibration_tasks if config_data.get("calibration") else generate_tasks
    train_size = config_data["train_size"] if args.train_size is None else args.train_size
    train_rows = make_rows(train_size, seed=options.seed)
    heldout_rows = generate_tasks(config_data["holdout_size"], seed=options.seed + 1_000_003)
    for item in args.teacher_tasks:
        rows = [json.loads(line) for line in item.read_text(encoding="utf-8").splitlines() if line.strip()]
        if any(type(row) is not dict or set(row) != {"task_id", "family", "error_family", "prompt", "task"}
               for row in rows):
            raise ValueError("Teacher tasks must use the synthetic PAVANA task schema")
        # Derive messages from verifier data, so imported text cannot override the task.
        from .tasks import _render, solve

        for row in rows:
            solve(row["task"])
            if row["family"] != row["task"]["family"] or row["error_family"] not in ERROR_FAMILIES:
                raise ValueError("Teacher task labels disagree with its verifier data")
            row["prompt"] = _render(row["task"])
        train_rows.extend(rows)
    holdout_keys = {task_digest(row) for row in heldout_rows}
    if any(task_digest(row) in holdout_keys for row in train_rows):
        raise ValueError("Generated tasks duplicate a held-out verifier case")
    curriculum_options = dict(contents["curriculum"])
    if args.curriculum is not None:
        curriculum_options["mode"] = args.curriculum
    curriculum = GoldilocksCurriculum(
        [row["task_id"] for row in train_rows], [row["task_id"] for row in heldout_rows],
        seed=options.seed, num_generations=options.num_generations, **curriculum_options,
    )
    output.mkdir(parents=True, exist_ok=True)
    save(output / "scope.json", {
        "scope": SYNTHETIC, "calibration_prompts": bool(config_data.get("calibration")),
        "prompt_version": PROMPT_VERSION,
        "training_count": len(train_rows), "heldout_count": len(heldout_rows),
        "training_sha256": digest(train_rows), "heldout_sha256": digest(heldout_rows),
    })
    write_jsonl(output / "train_tasks.jsonl", train_rows)
    write_jsonl(output / "heldout_tasks.jsonl", heldout_rows)
    dataset = Dataset.from_dict({key: [r[key] for r in train_rows] for key in ("task_id", "prompt")})
    eval_dataset = Dataset.from_dict({key: [r[key] for r in heldout_rows] for key in ("task_id", "prompt")})
    from .curriculum import make_sampler_factory

    sampler_factory = make_sampler_factory(curriculum, prompt_id_field="task_id")
    workers = args.reward_workers if args.reward_workers is not None else contents["reward"]["workers"]
    timeout = args.reward_timeout if args.reward_timeout is not None else contents["reward"]["timeout"]
    with RewardPool(workers=workers, timeout=timeout) as pool:
        trace = RewardTrace(pool, curriculum, output, train_rows, heldout_rows, options.num_generations)
        try:
            results = train_grpo(
                train_dataset=dataset, eval_dataset=eval_dataset if args.evaluate else None,
                options=options, reward_funcs=trace, sampler_factory=sampler_factory,
            )
        finally:
            save(output / "curriculum.json", curriculum.state_dict())
            save(output / "reward_summary.json", trace.summary())
    if results is not None:
        summary = trace.summary()
        generated = summary.get("completion_tokens")
        seconds = results["elapsed_seconds"]
        rollouts = results["rollouts"]
        run_report = {
            "scope": SYNTHETIC,
            "status": results["status"], "backend": options.backend, "model": options.model_name_or_path,
            "optimizer_steps": results["optimizer_steps"],
            "peak_cuda_allocated_bytes": results.get("peak_cuda_allocated_bytes"),
            "training_wall_s": seconds, "command_wall_s": time.perf_counter() - command_started,
            "reward": summary,
            "training_completion_tokens_per_wall_second": generated / seconds if generated is not None and seconds else None,
            "rollout": {**rollouts, "completion_tokens_per_rollout_second": (
                rollouts["completion_tokens"] / rollouts["seconds"] if rollouts["seconds"] else None
            )},
            "adapter_update_check": results.get("adapter_update_check"),
            "policy_scoring": results.get("policy_scoring"),
            "vllm_weight_sync": results.get("vllm_weight_sync"),
            "curriculum": curriculum.report(),
            "training_summary": str(output / "training_summary.json"),
            "adapter": results["adapter_path"],
        }
        save(output / "run_report.json", run_report)
        print(json.dumps({key: value for key, value in run_report.items() if key != "curriculum"}, indent=2), flush=True)
        if results["status"] == "no_verified_adapter_update":
            raise SystemExit("The run recorded no verified adapter update. See run_report.json and rewards.jsonl.")


def run_teacher(args):
    from .rewards import grade

    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new output folder for each teacher run")
    counts = Counter()
    if args.rewards:
        for line in args.rewards.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            if item.get("training") and item.get("reward") == 0 and item.get("error_family") in ERROR_FAMILIES:
                counts[item["error_family"]] += 1
    options = {"timeout": args.timeout, "seed": args.seed}
    if args.teacher_model:
        options["model"] = args.teacher_model
    focus = args.focus if args.focus is not None else teacher_focus(dict(counts), **options)
    rows = generate_tasks(args.count, seed=args.seed, focus=focus)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "teacher_tasks.jsonl", rows)
    receipts = []
    for row in rows[:args.verify]:
        try:
            receipt = teacher_answer(row, **options)
            receipt["graded"] = grade(row, receipt["completion"])
        except (OSError, ValueError, RuntimeError) as error:
            receipt = {"task_id": row["task_id"], "accepted": False, "detail": str(error)}
        receipts.append(receipt)
    write_jsonl(output / "teacher_receipts.jsonl", receipts)
    result = {"scope": SYNTHETIC, "prompt_version": PROMPT_VERSION, "focus": focus, "tasks": len(rows),
              "verified_teacher_answers": sum(
        item["accepted"] and item["graded"]["correct"] for item in receipts
    ), "requested_teacher_answers": len(receipts), "focus_errors": dict(counts)}
    save(output / "teacher_report.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "smoke"):
        group = sub.add_parser(name)
        group.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        group.add_argument("--profile", default="smoke" if name == "smoke" else "qwen4b")
        group.add_argument("--output", type=Path, required=True)
        group.add_argument("--model")
        group.add_argument("--backend", choices=BACKENDS)
        group.add_argument("--attention", dest="attn_implementation", choices=("sdpa", "flash_attention_2"))
        group.add_argument("--padding-free-policy-scoring", action=argparse.BooleanOptionalAction, default=None)
        group.add_argument("--quantization", choices=("none", "bnb-4bit"))
        group.add_argument("--allow-download", action="store_true")
        group.add_argument("--use-cpu", action="store_true")
        group.add_argument("--evaluate", action="store_true")
        group.add_argument("--max-steps", type=int)
        group.add_argument("--max-completion-length", type=int)
        group.add_argument("--per-device-train-batch-size", type=int)
        group.add_argument("--gradient-accumulation-steps", type=int)
        group.add_argument("--generation-batch-size", type=int)
        group.add_argument("--num-iterations", type=int)
        group.add_argument("--vllm-gpu-memory-utilization", type=float)
        group.add_argument("--train-size", type=int)
        group.add_argument("--seed", type=int)
        group.add_argument("--reward-workers", type=int)
        group.add_argument("--reward-timeout", type=float)
        group.add_argument("--curriculum", choices=("goldilocks", "uniform"))
        group.add_argument("--teacher-tasks", type=Path, action="append", default=[])
    teacher = sub.add_parser("teacher")
    teacher.add_argument("--output", type=Path, required=True)
    teacher.add_argument("--rewards", type=Path)
    teacher.add_argument("--focus", choices=ERROR_FAMILIES)
    teacher.add_argument("--teacher-model")
    teacher.add_argument("--count", type=int, default=16)
    teacher.add_argument("--verify", type=int, default=2)
    teacher.add_argument("--seed", type=int, default=731)
    teacher.add_argument("--timeout", type=float, default=20.)
    args = parser.parse_args(argv)
    if args.command == "teacher":
        if args.focus is None and args.rewards is None:
            teacher.error("Provide --rewards or --focus")
        run_teacher(args)
    else:
        run_training(args)

