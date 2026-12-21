"""Refresh a hosted Ultra search rule without sending local candidate data."""

from datetime import datetime, timezone
from http.client import HTTPException
import re
from time import monotonic

from ps.core import identity, read, save, utc
from .wing_advisor_synthetic_policy import EXERCISES, EXERCISE_HASHES, HOSTED_IDS, HOSTED_MODEL, request_verified_strategy
from .wing_search_policy import POLICY_FIELDS, POLICY_SCHEMA, STRATEGIES


REFRESH_SECONDS = 1800
RETRY_SECONDS = 300
MAX_POLICY_AGE_SECONDS = 21600
REQUEST_TIMEOUT_SECONDS = 55
SCHEMA = "pavana-ultra-synthetic-refresh-v1"
RETRY_ERRORS = (HTTPException, OSError, RuntimeError, ValueError, KeyError, TypeError, IndexError)


def validate(record):
    policy = record["policy"]
    checked_at = datetime.fromisoformat(record["updated_utc"])
    if (record["schema"] != SCHEMA or record["status"] != "confirmed"
            or checked_at.tzinfo is None or type(record["exercise"]) is not int
            or not 0 <= record["exercise"] < len(EXERCISES)
            or record["served_model"] not in HOSTED_IDS
            or re.fullmatch(r"[a-f0-9]{64}", record["response_sha256"]) is None
            or set(policy) != POLICY_FIELDS or policy["schema"] != POLICY_SCHEMA
            or policy["model_tag"] != HOSTED_MODEL or policy["strategy"] not in STRATEGIES
            or policy["synthetic_prompt_sha256"] != EXERCISE_HASHES[record["exercise"]]
            or record["receipt_sha256"] != identity({k: v for k, v in record.items() if k != "receipt_sha256"})):
        raise ValueError("Ultra policy failed its local provenance validation")
    return record


class UltraAdvisor:
    def __init__(self, directory, executor):
        self.directory = directory / "ultra-3d"
        self.executor = executor
        self.pending = None
        self.next_refresh = 0.0
        self.latest = None
        self.cached = None
        self.exercise = datetime.now(timezone.utc).hour % len(EXERCISES)
        try:
            self.cached = validate(read(self.directory / "validated-policy.json"))
        except RETRY_ERRORS:
            pass

    def current(self):
        if self.cached:
            verified_at = datetime.fromisoformat(self.cached["updated_utc"])
            age = (datetime.now(timezone.utc) - verified_at).total_seconds()
            if 0 <= age <= MAX_POLICY_AGE_SECONDS:
                return self.cached
        return None

    def tick(self):
        now = monotonic()
        if self.pending and self.pending[1].done():
            exercise, future = self.pending
            self.pending = None
            record = {"schema": SCHEMA, "requested_model": HOSTED_MODEL, "provider": "blockrun.ai",
                      "updated_utc": utc(), "exercise": exercise, "prompt_scope": "built_in_synthetic_only"}
            try:
                policy, metadata = future.result()
                record.update(status="confirmed", policy=policy, **metadata)
                record["receipt_sha256"] = identity(record)
                validate(record)
                evidence = self.directory / f"{record['response_sha256']}.json"
                save(evidence, record)
                save(self.directory / "validated-policy.json", record)
                self.cached = record
                self.next_refresh = now + REFRESH_SECONDS
            except RETRY_ERRORS as error:
                detail = f"{type(error).__name__}: {error}"
                record = {"schema": SCHEMA, "requested_model": HOSTED_MODEL, "provider": "blockrun.ai",
                          "updated_utc": utc(), "exercise": exercise, "prompt_scope": "built_in_synthetic_only",
                          "status": "retrying", "detail": detail}
                self.next_refresh = now + RETRY_SECONDS
            self.latest = record
            try:
                save(self.directory / "latest.json", record)
            except OSError:
                pass
        if self.pending is None and now >= self.next_refresh:
            exercise = self.exercise
            self.exercise = (exercise + 1) % len(EXERCISES)
            self.pending = exercise, self.executor.submit(
                request_verified_strategy, HOSTED_MODEL, exercise=exercise, timeout=REQUEST_TIMEOUT_SECONDS,
            )

    def snapshot(self):
        result = dict(self.latest or {"schema": SCHEMA, "status": "awaiting_response",
                                      "requested_model": HOSTED_MODEL, "prompt_scope": "built_in_synthetic_only"})
        record = self.current()
        result["request_pending"] = self.pending is not None
        result["active_policy"] = record["policy"]["strategy"] if record else None
        result["active_response_sha256"] = record["response_sha256"] if record else None
        result["fallback"] = None if record else "local_qwen_or_native"
        return result
