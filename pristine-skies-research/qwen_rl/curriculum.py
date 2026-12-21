"""Allocate whole GRPO groups using an online, binary-reward curriculum."""

from collections import Counter
from dataclasses import asdict, dataclass, field
import math
from numbers import Integral, Real
import random


@dataclass
class PromptHistory:
    groups: int = 0
    all_failed: int = 0
    all_passed: int = 0
    mixed: int = 0
    successful_rollouts: int = 0
    token_counted_groups: int = 0
    generated_tokens: int = 0
    mixed_group_tokens: int = 0
    recent_successes: list[int] = field(default_factory=list)


def _ids(values, label):
    values = tuple(values)
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"Expected nonempty text for each {label} prompt ID")
    if len(set(values)) != len(values):
        raise ValueError(f"Duplicate {label} prompt ID")
    return tuple(sorted(values))


class GoldilocksCurriculum:
    """Reserve cold-start and exploration capacity before favoring mixed groups.

    A group is informative for standard binary-reward GRPO when it contains
    at least one success and one failure. This scheduler changes allocation of
    future prompt groups. The trainer still owns generation, rewards and loss.
    """

    FORMAT = "pavana-goldilocks-v1"

    def __init__(self, training_ids, heldout_ids=(), *, seed=71, num_generations=4,
                 exploration_fraction=.2, min_observations=2, window=8, saturated_weight=.05,
                 mode="goldilocks"):
        self.training_ids = _ids(training_ids, "training")
        self.heldout_ids = _ids(heldout_ids, "held-out")
        if not self.training_ids or set(self.training_ids).intersection(self.heldout_ids):
            raise ValueError("Training and held-out prompt rosters must be nonoverlapping, with nonempty training")
        if type(num_generations) is not int or num_generations < 2:
            raise ValueError("GRPO requires at least two completions per prompt group")
        if (type(min_observations) is not int or type(window) is not int
                or not 1 <= min_observations <= window):
            raise ValueError("Expected at least one observation and a window large enough to contain it")
        if not 0 < exploration_fraction <= 1 or not 0 <= saturated_weight <= 1:
            raise ValueError("Expect a positive exploration fraction and a saturation weight in [0, 1]")
        if mode not in ("goldilocks", "uniform"):
            raise ValueError("Choose goldilocks or uniform curriculum")
        if type(seed) is not int:
            raise ValueError("The allocation seed must be an integer")

        self.seed = seed
        self.num_generations = num_generations
        self.exploration_fraction = exploration_fraction
        self.min_observations = min_observations
        self.window = window
        self.saturated_weight = saturated_weight
        self.mode = mode
        self._history = {prompt_id: PromptHistory() for prompt_id in self.training_ids}
        self._groups = {}

    def _prompt(self, prompt_id):
        if not isinstance(prompt_id, str) or prompt_id not in self._history:
            raise ValueError(f"Prompt is outside the permitted training roster: {prompt_id!r}")
        return self._history[prompt_id]

    def status(self, prompt_id):
        stats = self._prompt(prompt_id)
        trailing = stats.recent_successes[-self.min_observations:]
        if any(0 < passes < self.num_generations for passes in trailing):
            return "informative"
        if stats.groups < self.min_observations:
            return "cold"
        if all(passes == 0 for passes in trailing):
            return "saturated_hard"
        if all(passes == self.num_generations for passes in trailing):
            return "saturated_easy"
        return "saturated_alternating"

    def observe(self, prompt_id, rewards, completion_tokens=None, *, group_id=None):
        """Observe a fully gathered group and return whether it had nonzero reward variance."""
        stats = self._prompt(prompt_id)
        values = tuple(rewards)
        if len(values) != self.num_generations or any(
            isinstance(value, bool) or not isinstance(value, Real) or value not in (0, 1) for value in values
        ):
            raise ValueError("Expected a complete group of exact binary rewards")
        token_counts = None if completion_tokens is None else tuple(completion_tokens)
        if token_counts is not None and (len(token_counts) != self.num_generations or any(
            isinstance(value, bool) or not isinstance(value, Integral) or value < 0 for value in token_counts
        )):
            raise ValueError("Expected one nonnegative generated token count per completion")
        total_tokens = None if token_counts is None else int(sum(token_counts))
        successes = int(sum(values))
        mixed = 0 < successes < self.num_generations
        if group_id is not None:
            if not isinstance(group_id, str) or not group_id:
                raise ValueError("Expected a nonempty rollout group ID")
            signature = [prompt_id, [int(value) for value in values],
                         None if token_counts is None else [int(value) for value in token_counts]]
            if group_id in self._groups:
                if signature != self._groups[group_id]:
                    raise ValueError(f"Conflicting repeat of rollout group {group_id}")
                return mixed
            self._groups[group_id] = signature

        stats.groups += 1
        stats.all_failed += successes == 0
        stats.all_passed += successes == self.num_generations
        stats.mixed += mixed
        stats.successful_rollouts += successes
        stats.recent_successes.append(successes)
        if len(stats.recent_successes) > self.window:
            del stats.recent_successes[:-self.window]
        if total_tokens is not None:
            stats.token_counted_groups += 1
            stats.generated_tokens += total_tokens
            stats.mixed_group_tokens += total_tokens if mixed else 0
        return mixed

    def allocate(self, group_budget, step):
        """Return unique prompt IDs, one per group, for one fresh generation batch.

        Neither repeated allocation at the same step nor training on a cached
        batch advances observations. Expand or repeat each ID only within the
        training backend's complete prompt-group sampler.
        """
        if type(group_budget) is not int or not 1 <= group_budget <= len(self.training_ids):
            raise ValueError("A rollout batch needs one unique training prompt per group")
        if type(step) is not int or step < 0:
            raise ValueError("A fresh rollout batch needs a nonnegative step")
        rng = random.Random(f"{self.FORMAT}:{self.seed}:{step}")
        pool = list(self.training_ids)
        rng.shuffle(pool)
        if self.mode == "uniform":
            return pool[:group_budget]

        # Stochastic rounding preserves the exploration share even for one-group batches.
        expected = self.exploration_fraction * group_budget
        reserved = math.floor(expected)
        reserved += rng.random() < expected - reserved
        # Exploration revisits the least observed prompts. Randomized ties avoid
        # assigning meaning to the lexical order of prompt IDs.
        pool.sort(key=lambda prompt_id: self._history[prompt_id].groups)
        selected = pool[:reserved]
        pool = pool[reserved:]

        # Prioritize cold starts until the first useful gradient is observed.
        # A large roster can then revisit informative prompts early instead
        # of spending the entire run on first attempts.
        if not any(self.status(prompt_id) == "informative" for prompt_id in pool):
            take = [prompt_id for prompt_id in pool if self.status(prompt_id) == "cold"]
            take = take[:group_budget - len(selected)]
            selected.extend(take)
            taken = set(take)
            pool = [prompt_id for prompt_id in pool if prompt_id not in taken]
        while len(selected) < group_budget:
            categories = [self.status(prompt_id).split("_")[0] for prompt_id in pool]
            counts = Counter(categories)
            class_weights = {"informative": 1., "cold": .1, "saturated": self.saturated_weight}
            weights = [class_weights[category] / counts[category] for category in categories]
            # An entirely saturated pool must continue to be probed.
            choice = rng.choices(range(len(pool)), weights=weights, k=1)[0] if any(weights) else 0
            selected.append(pool.pop(choice))
        rng.shuffle(selected)
        return selected

    def report(self):
        """Return coverage plus reward-signal and generated-token accounting."""
        status_counts = {kind: 0 for kind in ("cold", "informative", "saturated_hard",
                                             "saturated_easy", "saturated_alternating")}
        seen = 0
        totals = PromptHistory()
        for prompt_id, stats in self._history.items():
            status_counts[self.status(prompt_id)] += 1
            seen += stats.groups > 0
            totals.groups += stats.groups
            totals.mixed += stats.mixed
            totals.all_failed += stats.all_failed
            totals.all_passed += stats.all_passed
            totals.successful_rollouts += stats.successful_rollouts
            totals.token_counted_groups += stats.token_counted_groups
            totals.generated_tokens += stats.generated_tokens
            totals.mixed_group_tokens += stats.mixed_group_tokens
        rollouts = totals.groups * self.num_generations
        return {
            "mode": self.mode,
            "training_prompts": len(self.training_ids),
            "heldout_prompts_excluded": len(self.heldout_ids),
            "observed_training_prompts": seen,
            "prompt_coverage": seen / len(self.training_ids),
            "prompt_status_counts": status_counts,
            "observed_groups": totals.groups,
            "mixed_reward_groups": totals.mixed,
            "all_failed_groups": totals.all_failed,
            "all_passed_groups": totals.all_passed,
            "effective_group_fraction": totals.mixed / totals.groups if totals.groups else None,
            "observed_rollouts": rollouts,
            "successful_rollouts": totals.successful_rollouts,
            "rollout_success_fraction": totals.successful_rollouts / rollouts if rollouts else None,
            "token_counted_groups": totals.token_counted_groups,
            "generated_completion_tokens": totals.generated_tokens,
            "mixed_group_completion_tokens": totals.mixed_group_tokens,
            "mixed_group_token_fraction": (
                totals.mixed_group_tokens / totals.generated_tokens if totals.generated_tokens else None
            ),
            "token_scope": "Generated completion tokens in mixed groups before optimizer masking.",
        }

    def _configuration(self):
        return {
            "training_ids": list(self.training_ids), "heldout_ids": list(self.heldout_ids),
            "seed": self.seed, "num_generations": self.num_generations,
            "exploration_fraction": self.exploration_fraction, "min_observations": self.min_observations,
            "window": self.window, "saturated_weight": self.saturated_weight, "mode": self.mode,
        }

    def state_dict(self):
        return {
            "format": self.FORMAT,
            "configuration": self._configuration(),
            "prompts": {prompt_id: asdict(stats) for prompt_id, stats in self._history.items()},
            "group_ids": {
                group_id: [prompt_id, rewards.copy(), None if tokens is None else tokens.copy()]
                for group_id, (prompt_id, rewards, tokens) in self._groups.items()
            },
        }

    def load_state_dict(self, state):
        if (state.get("format") != self.FORMAT or state.get("configuration") != self._configuration()
                or set(state.get("prompts", {})) != set(self.training_ids)):
            raise ValueError("Curriculum checkpoint uses a different prompt roster or settings")
        prompts = {}
        for prompt_id, counters in state["prompts"].items():
            stats = PromptHistory(**counters)
            if (stats.groups != stats.mixed + stats.all_failed + stats.all_passed
                    or len(stats.recent_successes) != min(stats.groups, self.window)
                    or any(not 0 <= value <= self.num_generations for value in stats.recent_successes)
                    or not 0 <= stats.mixed_group_tokens <= stats.generated_tokens):
                raise ValueError("Inconsistent prompt accounting in curriculum checkpoint")
            stats.recent_successes = stats.recent_successes.copy()
            prompts[prompt_id] = stats
        groups = {}
        for group_id, (prompt_id, rewards, tokens) in state["group_ids"].items():
            if prompt_id not in prompts:
                raise ValueError("Checkpoint records an observation outside the training roster")
            groups[group_id] = [prompt_id, rewards.copy(), None if tokens is None else tokens.copy()]
        self._history, self._groups = prompts, groups


class CurriculumRepeatSampler:
    """Single-process TRL RepeatSampler layout with adaptive prompt allocation."""

    def __init__(self, curriculum, prompt_ids, group_batch_size, repeat_count):
        if (type(group_batch_size) is not int or not 1 <= group_batch_size <= len(prompt_ids)
                or type(repeat_count) is not int or repeat_count < 1):
            raise ValueError("Invalid full-generation group batch or repeat count")
        if _ids(prompt_ids, "dataset") != curriculum.training_ids:
            raise ValueError("The trainer dataset must contain exactly the permitted training prompt IDs")
        self.curriculum = curriculum
        self.indices = {prompt_id: index for index, prompt_id in enumerate(prompt_ids)}
        self.group_batch_size = group_batch_size
        self.repeat_count = repeat_count
        self.batches_per_epoch = len(self.indices) // group_batch_size
        self.epoch = 0

    def set_epoch(self, epoch):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Expected a nonnegative sampler epoch")
        self.epoch = epoch

    def __len__(self):
        return (self.batches_per_epoch * self.group_batch_size
                * self.curriculum.num_generations * self.repeat_count)

    def __iter__(self):
        first_step = self.epoch * self.batches_per_epoch
        for step in range(first_step, first_step + self.batches_per_epoch):
            selection = self.curriculum.allocate(self.group_batch_size, step)
            block = [self.indices[prompt_id] for prompt_id in selection
                     for _ in range(self.curriculum.num_generations)]
            for _ in range(self.repeat_count):
                yield from block


def make_sampler_factory(curriculum, *, prompt_id_field="id"):
    """Build the sampler hook for the local single-process GRPO training entry point.

    TRL consumes one full block of repeated prompt rows for each generation.
    Accelerate may fetch a future block before a preceding reward is recorded.
    Every newly allocated block uses the most recent observations then available.
    """
    def factory(trainer, dataset):
        if trainer.accelerator.num_processes != 1 or trainer.args.dataloader_num_workers != 0:
            raise ValueError("The online curriculum requires one training process and zero loader workers")
        generations = trainer.num_generations
        if generations != curriculum.num_generations or trainer.args.generation_batch_size % generations:
            raise ValueError("The trainer's generation batch does not match the curriculum's whole groups")
        prompt_ids = [dataset[i][prompt_id_field] for i in range(len(dataset))]
        return CurriculumRepeatSampler(
            curriculum,
            prompt_ids,
            trainer.args.generation_batch_size // generations,
            trainer.num_iterations * trainer.args.steps_per_generation,
        )

    return factory
