"""Exact synthetic rewards with a disposable Windows-safe process pool."""

import json
import math
import multiprocessing as mp
import threading
from time import monotonic

from .tasks import MAX_COMPLETION_CHARS, parse_answer, solve


class RewardTimeout(TimeoutError):
    """The complete reward batch exceeded its deadline and workers were reclaimed."""


def _task_data(value):
    if not isinstance(value, dict):
        raise ValueError("Reward input must be a synthetic task dictionary")
    return value["task"] if "task" in value else value


def _completion_text(value):
    if isinstance(value, list) and len(value) == 1:
        message = value[0]
        if not isinstance(message, dict) or message.get("role") != "assistant":
            return None
        value = message.get("content")
    return value if isinstance(value, str) and len(value) <= MAX_COMPLETION_CHARS else None


def grade(task, completion):
    """Score exactly one answer. Invalid or incorrect model output earns zero."""
    expected = solve(_task_data(task))
    try:
        answer = parse_answer(_completion_text(completion))
    except (ValueError, RecursionError):
        return {"reward": 0.0, "correct": False, "format_ok": False, "error": "invalid_format"}
    correct = answer == expected
    if correct:
        error = None
    elif answer["winner"] != expected["winner"]:
        error = "wrong_winner"
    else:
        error = "wrong_value"
    return {"reward": float(correct), "correct": correct, "format_ok": True, "error": error}


def _reward_worker(payload):
    task, completion = json.loads(payload)
    return grade(task, completion)


class RewardPool:
    """Use a persistent spawn pool but kill every child after a timed-out batch."""

    def __init__(self, workers=2, timeout=8.0):
        if type(workers) is not int or workers < 1:
            raise ValueError("Reward workers must be a positive integer")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Reward deadline must be finite and positive")
        self.workers = workers
        self.timeout = float(timeout)
        self._pool = None
        self._lock = threading.Lock()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, _exc, _traceback):
        self.close(terminate=exc_type is not None)

    def _close(self, terminate):
        if self._pool is None:
            return
        pool = self._pool
        self._pool = None
        try:
            if terminate:
                pool.terminate()
            else:
                pool.close()
        finally:
            pool.join()

    def close(self, *, terminate=False):
        with self._lock:
            self._close(terminate)

    def grade(self, pairs):
        """Grade one entire ordered batch or fail without returning partial scores."""
        deadline = monotonic() + self.timeout
        payloads = [
            json.dumps([_task_data(task), _completion_text(completion)], allow_nan=False, separators=(",", ":"))
            for task, completion in pairs
        ]
        if not payloads:
            return []
        with self._lock:
            if monotonic() >= deadline:
                raise RewardTimeout(f"Reward batch exceeded {self.timeout:g} seconds before dispatch")
            if self._pool is None:
                self._pool = mp.get_context("spawn").Pool(self.workers)
            try:
                batch = self._pool.map_async(_reward_worker, payloads, chunksize=1)
                return batch.get(timeout=max(0.0, deadline - monotonic()))
            except mp.TimeoutError as error:
                self._close(terminate=True)
                raise RewardTimeout(f"Reward batch exceeded {self.timeout:g} seconds") from error
            except BaseException:
                self._close(terminate=True)
                raise


def grade_many(tasks, completions, *, workers=2, timeout=8.0):
    with RewardPool(workers=workers, timeout=timeout) as pool:
        return pool.grade(zip(tasks, completions, strict=True))

