"""Bounded background work for the continuous native search."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from ps.core import identity, read, save, utc
from .wing_advisor_continuous import UltraAdvisor
from .wing_search_policy import rank_options
from .wing_search_resources import BudgetStopped, NativeBudget


QWEN_PERIOD = 6
QWEN_STARTUP_HEADROOM = 4_000_000_000
ADVISORY_ERRORS = (OSError, RuntimeError, ValueError, KeyError, ImportError, TimeoutError)


class SearchServices:
    def __init__(self, directory, advisor_policy=None, ultra_advisor=False):
        self.directory = Path(directory)
        self.budget = NativeBudget(directory)
        self.stack = ExitStack()
        self.fine = None
        self.qwen = None
        self.advisor_policy = advisor_policy
        self.use_ultra = ultra_advisor
        self.ultra = None
        self.fixed_advice = None
        self.choice = None
        self.advice_last_round = None
        self.stopping = False

    def __enter__(self):
        # These executors schedule at most one task of each kind. The fine
        # adapter runs individual one-thread native cases under the same budget.
        self.local = self.stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix="fine-dispatch"))
        if self.advisor_policy is None:
            self.advisor = self.stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix="wing-qwen"))
        if self.use_ultra:
            host = self.stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix="wing-ultra"))
            self.ultra = UltraAdvisor(self.directory, host)
        return self

    def __exit__(self, *exc):
        self.stopping = True
        return self.stack.__exit__(*exc)

    def stopped(self):
        return self.stopping or (self.directory / "STOP").exists()

    def refresh_advisor(self):
        if self.ultra is not None and not self.stopped():
            self.ultra.tick()

    def needs_history(self):
        if self.advisor_policy is not None:
            return self.advisor_policy["strategy"] == "diverse"
        record = self.ultra.current() if self.ultra is not None else None
        return bool(record and record["policy"]["strategy"] == "diverse")

    def submit_fine(self, key, ordinal, offsets):
        if self.fine is not None or self.stopped():
            return False
        self.fine = key, ordinal, self.local.submit(self.run_fine, ordinal, offsets)
        return True

    def run_fine(self, ordinal, offsets):
        from .wing_search_fine_fast import evaluate_fine_fast

        def progress(event):
            save(self.directory / "fine-live.json", {
                "ordinal": ordinal, "updated_utc": utc(), "event": event,
            })

        limit = self.budget.snapshot()["slot_limits"]["fine"]
        return evaluate_fine_fast(
            self.directory / "fine-accelerated", offsets, parallel=limit,
            on_progress=progress,
            reserve=lambda: self.budget.reserve("fine", stop_requested=self.stopped),
        )

    def collect_fine(self):
        if not self.fine or not self.fine[2].done():
            return None
        key, ordinal, future = self.fine
        self.fine = None
        try:
            return key, ordinal, future.result()
        except (BudgetStopped, CancelledError):
            return None
        except ADVISORY_ERRORS as error:
            return key, ordinal, {
                "status": "solver_or_io_retryable",
                "detail": f"{type(error).__name__}: {error}",
            }

    def submit_advice(self, round_id, context, options, bounds, *, anchor=None, history=()):
        if self.qwen or self.stopped() or self.advice_last_round == round_id or not options:
            return False
        ultra_record = self.ultra.current() if self.ultra is not None else None
        policy = self.advisor_policy or (ultra_record["policy"] if ultra_record else None)
        if policy is not None:
            self.choose_fixed(round_id, options, bounds, anchor, history, policy, ultra_record)
            self.advice_last_round = round_id
            return True
        resources = self.budget.snapshot()
        used = resources["physical_used_bytes"]
        solver_reserve = resources["startup_reserve_bytes"] * resources["slot_limits"]["total"]
        if used is None or used + solver_reserve + QWEN_STARTUP_HEADROOM > resources["physical_limit_bytes"]:
            return False
        self.advice_last_round = round_id
        from .wing_search_qwen import review_milestone
        path = self.directory / "qwen-3d" / f"round-{round_id:06d}.json"
        self.qwen = path, options, self.advisor.submit(
            review_milestone, context, options, bounds=bounds, receipt_path=path, timeout=45,
        )
        return True

    def choose_fixed(self, round_id, options, bounds, anchor, history, policy, ultra_record):
        from .wing_search_qwen import clean_options

        options = clean_options(options, bounds)
        archive = [list(map(float, point)) for point in history] if policy["strategy"] == "diverse" else []
        ordered = rank_options(options, bounds, policy["strategy"], anchor, archive)
        winner = ordered[0]
        request = {
            "policy": policy, "bounds": list(map(float, bounds)), "options": options,
            "anchor": list(map(float, anchor)), "history": archive,
        }
        if ultra_record is not None:
            request["ultra_response_sha256"] = ultra_record["response_sha256"]
        request_sha256 = identity(request)
        path = self.directory / "fixed-policy-3d" / f"round-{round_id:06d}-{request_sha256[:20]}.json"
        receipt = {
            "status": "reviewed", "policy": policy, "request_sha256": request_sha256,
            "option_id": winner["id"], "ranked_candidate_ids": [option["id"] for option in ordered],
            "network_used": False, "benchmark_promotion_eligible": False,
        }
        if path.is_file():
            prior = read(path)
            if type(prior) is not dict:
                raise ValueError("Fixed wing advisor receipt must be a JSON object")
            signature = prior.pop("receipt_sha256", None)
            if (signature != identity(prior) or identity(prior.get("request_data")) != request_sha256
                    or any(prior.get(key) != value for key, value in receipt.items())):
                raise ValueError("Fixed wing advisor receipt failed its local provenance check")
        else:
            record = {**receipt, "completed_at_utc": utc(), "request_data": request}
            save(path, {**record, "receipt_sha256": identity(record)})
        self.fixed_advice = {**receipt, "receipt_path": str(path)}
        kind = "ultra_policy" if ultra_record is not None else "fixed_policy"
        self.choice = {**winner, "advisor_kind": kind}, path

    def advise(self):
        if self.qwen and self.qwen[2].done():
            path, options, future = self.qwen
            self.qwen = None
            try:
                receipt = future.result()
                if receipt.get("status") == "reviewed":
                    match = next((row for row in options if row["id"] == receipt["option_id"]), None)
                    if match:
                        self.choice = match, path
                save(self.directory / "qwen-3d-latest.json", {
                    "receipt_path": str(path), "status": receipt.get("status"),
                    "option_id": receipt.get("option_id"), "model": receipt.get("model_tag"),
                    "response_sha256": receipt.get("response_sha256"), "updated_utc": utc(),
                })
            except ADVISORY_ERRORS as error:
                save(self.directory / "qwen-3d-latest.json", {
                    "receipt_path": str(path), "status": "fallback", "detail": str(error), "updated_utc": utc(),
                })
        choice, self.choice = self.choice, None
        return choice

    def snapshot(self):
        result = {"resources": self.budget.snapshot()}
        if self.ultra is not None:
            result["ultra_advisor"] = self.ultra.snapshot()
        if self.advisor_policy is not None or self.fixed_advice is not None:
            result["fixed_policy_advisor"] = self.fixed_advice or {"policy": self.advisor_policy, "network_used": False}
        if self.fine:
            _, ordinal, future = self.fine
            result["fine_async"] = {"ordinal": ordinal, "stage": "running", "done": future.done()}
        for key, name in (("fine_progress", "fine-live.json"), ("qwen", "qwen-3d-latest.json")):
            path = self.directory / name
            try:
                result[key] = read(path)
            except (OSError, ValueError):
                pass
        if self.qwen:
            result["qwen_pending"] = str(self.qwen[0])
        return result

