"""Acquire the seed-11 five-shape Wind AI training cohort and all author holdouts."""

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import msvcrt
import os
import sys
import time
from uuid import uuid4

import h5py

from ps.core import ROOT, digest
from .airfoil_data_subsonic import PinnedRangeFile, SOURCE_ETAG
from .windai_field_pilot import BRANCH, STORE, checked_store, load_shape


SCALAR_REPORT = ROOT / "artifacts/airfoil_tandem/windai-paper-method/scalar-report.json"
STATE = STORE / "author-five-acquisition.json"
SCHEMA = "pavana-windai-field-acquisition-v2"
SOURCE_LIMIT = 12 * 2**30
SHAPE_LIMIT = 192 * 2**20
MAX_TRIES = 4
LEGACY_SCHEMA = "pavana-windai-field-acquisition-v1"
LEGACY_SOURCE_LIMIT = 6 * 2**30
LEGACY_SHAPE_LIMIT = 96 * 2**20
LEGACY_LIMIT_ERROR = "Per-shape 96 MiB Wind AI transfer budget reached"


class BudgetExceeded(RuntimeError):
    def __init__(self, cumulative):
        self.cumulative = cumulative
        super().__init__(f"Cumulative {SOURCE_LIMIT // 2**30} GiB Wind AI field transfer budget reached" if cumulative
                         else f"Per-shape {SHAPE_LIMIT // 2**20} MiB Wind AI transfer budget reached")


def now():
    return datetime.now(timezone.utc).isoformat()


def selection():
    report = json.loads(SCALAR_REPORT.read_bytes())
    test = list(range(1770, 1830))
    if (report["format"] != "pavana-windai-polar-learning-curve-v1"
            or report["source"]["etag"] != SOURCE_ETAG or report["source"]["source_group"] != BRANCH
            or report["test_shape_ids"] != test):
        raise ValueError("Scalar curve references a different Wind AI source or author holdout")
    selected, = [run for run in report["runs"] if run["training_budget"] == 5 and run["seed"] == 11]
    train, validation = selected["fit_shape_ids"], selected["validation_shape_ids"]
    if (len(train) != 4 or len(validation) != 1 or len(set(train + validation)) != 5
            or any(type(shape) is not int or not 0 <= shape < 1770 for shape in train + validation)):
        raise ValueError("Expected four training and one inner-validation geometry outside the author holdout")
    return {"schema": SCHEMA, "etag": SOURCE_ETAG, "source_branch": BRANCH, "seed": 11, "training_budget": 5,
            "fit_shape_ids": train, "validation_shape_ids": validation, "test_shape_ids": test,
            "cumulative_http_byte_limit": SOURCE_LIMIT, "per_shape_per_attempt_byte_limit": SHAPE_LIMIT}


@contextmanager
def worker_lease():
    with (STORE / "author-five-acquisition.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            yield False
        else:
            try:
                yield True
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def write_state(state):
    state["updated_utc"] = now()
    pending = STATE.with_name(f".{STATE.name}.{uuid4().hex}.pending")
    try:
        with pending.open("x", encoding="utf-8") as out:
            json.dump(state, out, indent=2, allow_nan=False)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        for attempt in range(8):
            try:
                os.replace(pending, STATE)
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.1 * (attempt + 1))
    finally:
        pending.unlink(missing_ok=True)


def get_state(plan):
    if not STATE.exists():
        return {"plan": plan, "scalar_report_sha256": digest(SCALAR_REPORT), "created_utc": now(),
                "phase": "ready", "retained_shape_count": 0, "charged_http_bytes": 0, "shapes": {}}
    state = json.loads(STATE.read_bytes())
    old_plan = state["plan"]
    legacy_plan = {**plan, "schema": LEGACY_SCHEMA, "cumulative_http_byte_limit": LEGACY_SOURCE_LIMIT,
                   "per_shape_per_attempt_byte_limit": LEGACY_SHAPE_LIMIT}
    if old_plan not in (plan, legacy_plan):
        raise ValueError("The saved acquisition plan differs from the requested geometry cohort")
    charged = state["charged_http_bytes"]
    if type(charged) is not int or not 0 <= charged <= old_plan["cumulative_http_byte_limit"]:
        raise ValueError("Invalid acquisition transfer ledger")
    if any(type(row["charged_http_bytes"]) is not int or row["charged_http_bytes"] < 0
           for row in state["shapes"].values()) or sum(row["charged_http_bytes"] for row in state["shapes"].values()) != charged:
        raise ValueError("Acquisition transfer totals do not match the per-shape ledger")
    if old_plan == legacy_plan:
        retried = []
        for shape, row in state["shapes"].items():
            if row.get("phase") == "retryable" and row.get("error") == LEGACY_LIMIT_ERROR:
                row["attempts_under_v1_limit"] = row["attempts"]
                row["attempts"] = 0
                retried.append(int(shape))
        state["plan"] = plan
        state["budget_migration"] = {"from": LEGACY_SCHEMA, "migrated_utc": now(),
                                     "prior_charged_http_bytes": charged, "retry_allowance_reset_for": retried,
                                     "prior_source_limit_bytes": LEGACY_SOURCE_LIMIT,
                                     "prior_shape_limit_bytes": LEGACY_SHAPE_LIMIT}
        if state["phase"] != "ready_for_field_training":
            state.update(phase="ready", current_shape=None)
        write_state(state)
    return state


def run(plan, state):
    # Register the prior verified author-holdout pilot shard before downloading new training fields.
    tests = plan["test_shape_ids"]
    total = tests[:1] + plan["fit_shape_ids"] + plan["validation_shape_ids"] + tests[1:]
    state["required_shape_count"] = len(total)
    for shape in total:
        row = state["shapes"].setdefault(str(shape), {"attempts": 0, "charged_http_bytes": 0})
        if row.get("phase") == "verified" or row["attempts"] >= MAX_TRIES:
            continue
        row.update(phase="acquiring", attempts=row["attempts"] + 1, error=None, started_utc=now())
        state.update(phase="acquiring", current_shape=shape)
        write_state(state)
        request_bytes = 0

        def reserve(count):
            nonlocal request_bytes
            if state["charged_http_bytes"] + count > SOURCE_LIMIT:
                raise BudgetExceeded(cumulative=True)
            if request_bytes + count > SHAPE_LIMIT:
                raise BudgetExceeded(cumulative=False)
            request_bytes += count
            row["charged_http_bytes"] += count
            state["charged_http_bytes"] += count
            write_state(state)

        try:
            with PinnedRangeFile(limit_bytes=SHAPE_LIMIT, reserve_request=reserve) as remote, h5py.File(remote, "r") as source:
                path = load_shape(source, shape)
            row.update(phase="verified", file=path.name, sha256=digest(path), bytes=path.stat().st_size,
                       finished_utc=now())
            state["retained_shape_count"] = sum(item.get("phase") == "verified" for item in state["shapes"].values())
        except BudgetExceeded as error:
            row.update(phase="retryable", error=str(error))
            if error.cumulative:
                state["phase"] = "transfer_budget_reached"
                return
            state["phase"] = "retry_waiting"
        except (OSError, ValueError, KeyError) as error:
            row.update(phase="retryable", error=str(error), finished_utc=now())
        finally:
            write_state(state)
    if state["retained_shape_count"] == len(total):
        state.update(phase="ready_for_field_training", current_shape=None, finished_utc=now())
    else:
        phase = "retry_waiting" if any(row["phase"] != "verified" and row["attempts"] < MAX_TRIES
                                        for row in state["shapes"].values()) else "retry_limit_reached"
        state.update(phase=phase, current_shape=None)
    write_state(state)


def main():
    checked_store()
    mount = STORE.anchor
    for path in (STORE, *STORE.parents):
        if str(path).casefold() != mount.casefold() and getattr(path.lstat(), "st_file_attributes", 0) & 0x400:
            raise ValueError("Field acquisition may only write to ordinary directories on the registered Seagate")
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
        print("Could not lower Windows worker priority", file=sys.stderr)
    with worker_lease() as owned:
        if not owned:
            return
        plan = selection()
        state = get_state(plan)
        if state.get("phase") not in ("ready_for_field_training", "transfer_budget_reached", "retry_limit_reached"):
            run(plan, state)


if __name__ == "__main__":
    main()
