"""Keep PAVANA structural adapter training running in a separate Windows worker."""

import argparse
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from ps.core import ROOT, read, utc


GIB = 1024 ** 3
MIB = 1024 ** 2
POLL_SECONDS = 5
RAM_START_HEADROOM_GIB = 3
GPU_STOP_FREE_MIB = 512
VERIFIED_ADAPTERS_TO_KEEP = 3
GENERATED_WEIGHT_FILES = ("adapter_model.safetensors", "optimizer.pt")
STATE_FORMAT = 1
WORK = ROOT.parents[1] / "work"
DEFAULT_WORK = WORK / "qwen_rl_runtime" / "structural_continuous"
DEFAULT_DATA = WORK / "pavana_sustainable_structures"
DEFAULT_MODEL = WORK / "qwen_rl_runtime" / "Qwen3-0.6B-c1899de289-verified"


def safe_save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=path.name + ".tmp-", delete=False,
    ) as stream:
        temporary = Path(stream.name)
        stream.write(payload)
    try:
        for attempt in range(6):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(.10 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def read_or(path, default):
    try:
        return read(path)
    except FileNotFoundError:
        return default


@contextmanager
def worker_lock(directory):
    import msvcrt

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "worker.lock").open("a+b") as stream:
        if not stream.seek(0, os.SEEK_END):
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            yield False
        else:
            yield True


class MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", wintypes.DWORD), ("percent", wintypes.DWORD),
        ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
        ("page_total", ctypes.c_ulonglong), ("page_available", ctypes.c_ulonglong),
        ("virtual_total", ctypes.c_ulonglong), ("virtual_available", ctypes.c_ulonglong),
        ("extended_available", ctypes.c_ulonglong),
    ]


class JobLimits(ctypes.Structure):
    _fields_ = [
        ("process_cpu_limit", ctypes.c_longlong), ("job_cpu_limit", ctypes.c_longlong),
        ("flags", wintypes.DWORD), ("working_set_min", ctypes.c_size_t),
        ("working_set_max", ctypes.c_size_t), ("process_limit", wintypes.DWORD),
        ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
        ("scheduling", wintypes.DWORD),
    ]


class JobExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("limits", JobLimits), ("io_counters", ctypes.c_ulonglong * 6),
        ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
        ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t),
    ]


class ChildJob:
    """Contain only this round's subprocesses and reap them if the supervisor exits."""

    def __enter__(self):
        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        signatures = {
            "CreateJobObjectW": ([ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE),
            "SetInformationJobObject": (
                [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD], wintypes.BOOL,
            ),
            "AssignProcessToJobObject": ([wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
            "TerminateJobObject": ([wintypes.HANDLE, wintypes.UINT], wintypes.BOOL),
            "CloseHandle": ([wintypes.HANDLE], wintypes.BOOL),
        }
        for name, (argtypes, restype) in signatures.items():
            function = getattr(self.api, name)
            function.argtypes = argtypes
            function.restype = restype
        self.handle = self.api.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        settings = JobExtendedLimits()
        settings.limits.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.api.SetInformationJobObject(self.handle, 9, ctypes.byref(settings), ctypes.sizeof(settings)):
            failure = ctypes.WinError(ctypes.get_last_error())
            self.api.CloseHandle(self.handle)
            raise failure
        return self

    def assign(self, process):
        if not self.api.AssignProcessToJobObject(self.handle, wintypes.HANDLE(int(process._handle))):
            raise ctypes.WinError(ctypes.get_last_error())

    def terminate(self):
        if not self.api.TerminateJobObject(self.handle, 1):
            raise ctypes.WinError(ctypes.get_last_error())

    def __exit__(self, *_exception):
        self.api.CloseHandle(self.handle)


def resources(gpu):
    mem = MemoryStatus()
    mem.length = ctypes.sizeof(mem)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
        raise OSError("Could not read Windows physical memory")
    result = subprocess.run(
        ["nvidia-smi", "--id", str(gpu), "--query-gpu=memory.used,memory.total",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=5, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    used, total = map(int, result.stdout.strip().split(","))
    if not 0 <= used <= total or total <= 0:
        raise ValueError("NVIDIA returned invalid GPU memory totals")
    return {
        "gpu_index": gpu,
        "ram_used_gib": round((mem.total - mem.available) / GIB, 3),
        "ram_total_gib": round(mem.total / GIB, 3),
        "gpu_used_mib": used,
        "gpu_total_mib": total,
    }


def control(directory):
    value = read_or(directory / "control.json", {"action": "run"})
    action = value.get("action")
    if action not in {"run", "pause", "stop"}:
        raise ValueError("Unrecognized structural training control action")
    return action


def adapter_path(value, container):
    if not isinstance(value, str) or not Path(value).is_absolute():
        return None
    candidate = Path(value).resolve()
    if (candidate.is_relative_to(container.resolve())
            and all(file.is_file() and file.stat().st_size > 0 for file in (
                candidate / "adapter_config.json", candidate / "adapter_model.safetensors",
            ))):
        return str(candidate)
    return None


def protected_adapters(checkpoint):
    return {
        value for value in (
            checkpoint["working_adapter"], checkpoint["champion_adapter"],
            *checkpoint.get("recent_verified_adapters", ()),
        ) if value
    }


def owned_adapter(directory, receipt):
    if not isinstance(receipt, dict):
        return None
    number = receipt.get("number")
    if (type(number) is not int or number < 0 or receipt.get("training_verified") is not True
            or receipt.get("result") not in {"trained", "promoted"}):
        return None
    adapter = directory.resolve() / "runs" / f"round-{number:06d}" / "adapter"
    if (receipt.get("candidate_adapter") == str(adapter) and receipt.get("output") == str(adapter.parent)
            and adapter.resolve() == adapter):
        return adapter
    return None


def retire_old_adapters(directory, checkpoint):
    """Remove only heavyweight files from old, receipt-owned training checkpoints."""
    queue = checkpoint.get("adapter_retirement_queue", [])
    if not queue:
        return
    protected = protected_adapters(checkpoint)
    pending = []
    for value in queue:
        if not isinstance(value, str) or value in protected:
            continue
        round_name = Path(value).parent.name
        try:
            receipt = read_or(directory / "receipts" / f"{round_name}.json", {})
            adapter = owned_adapter(directory, receipt)
            if adapter is None or str(adapter) != value:
                continue
            for name in GENERATED_WEIGHT_FILES:
                weight = adapter / name
                if weight.resolve() == weight and weight.is_file():
                    weight.unlink(missing_ok=True)
        except (OSError, ValueError, RuntimeError):
            pending.append(value)
    if pending != queue:
        checkpoint["adapter_retirement_queue"] = pending
        safe_save(directory / "checkpoint.json", checkpoint)


def initialize_adapter_history(directory, checkpoint):
    if "recent_verified_adapters" in checkpoint:
        return
    history = []
    for path in (directory / "receipts").glob("round-*.json"):
        try:
            receipt = read(path)
            adapter = owned_adapter(directory, receipt)
            if adapter is not None and adapter_path(str(adapter), adapter.parent):
                history.append((receipt["number"], str(adapter)))
        except (OSError, ValueError, RuntimeError):
            continue
    ordered = list(dict.fromkeys(value for _, value in sorted(history, reverse=True)))
    checkpoint["recent_verified_adapters"] = ordered[:VERIFIED_ADAPTERS_TO_KEEP]
    checkpoint["adapter_retirement_queue"] = sorted(set(ordered) - protected_adapters(checkpoint))
    safe_save(directory / "checkpoint.json", checkpoint)


def free_disk_gib(directory):
    return shutil.disk_usage(directory).free / GIB


def child_environment(gpu):
    return {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "WANDB_MODE": "disabled",
        "TOKENIZERS_PARALLELISM": "false",
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
    }


def write_status(options, checkpoint, phase, **details):
    safe_save(options.work_dir / "status.json", {
        "phase": phase,
        "supervisor_pid": os.getpid(),
        "updated_utc": utc(),
        "data_root": str(options.data_root),
        "model": str(options.model),
        "configured_round_steps": options.steps,
        "configured_ram_limit_gib": options.ram_limit_gib,
        "configured_min_free_disk_gib": options.min_free_disk_gib,
        "working_adapter": checkpoint["working_adapter"],
        "champion_adapter": checkpoint["champion_adapter"],
        "recent_verified_adapters": checkpoint.get("recent_verified_adapters", []),
        "last_round": checkpoint.get("last_round"),
        **details,
    })


def finalize_round(options, checkpoint, outcome, returncode=None):
    pending = checkpoint["pending"]
    recent = checkpoint.setdefault(
        "recent_verified_adapters", [checkpoint["working_adapter"]] if checkpoint["working_adapter"] else [],
    )
    former = protected_adapters(checkpoint)
    report_path = Path(pending["output"]) / "run_report.json"
    try:
        report = read_or(report_path, {})
        if not isinstance(report, dict):
            raise ValueError("Training reported a non-object receipt")
    except (ValueError, OSError) as error:
        report = {}
        outcome = f"invalid run report: {error}"
    candidate = adapter_path(report.get("adapter_path"), report_path.parent)
    if (outcome in {"completed", "supervisor_recovered"} and returncode in {None, 0}
            and report.get("training_verified") is True and candidate):
        checkpoint["working_adapter"] = candidate
        checkpoint["recent_verified_adapters"] = list(dict.fromkeys([candidate, *recent]))[:VERIFIED_ADAPTERS_TO_KEEP]
        if report.get("promote") is True and report.get("accepted") is True:
            checkpoint["champion_adapter"] = candidate
        result = "promoted" if checkpoint["champion_adapter"] == candidate else "trained"
    elif outcome == "completed":
        result = "unverified" if returncode == 0 else "training_failed"
    else:
        result = outcome
    record = {
        **pending,
        "finished_utc": utc(),
        "result": result,
        "returncode": returncode,
        "run_report": str(report_path) if report else None,
        "dataset_revision": report.get("dataset_revision"),
        "candidate_adapter": candidate,
        "training_verified": report.get("training_verified") is True and candidate is not None,
        "champion_adapter": checkpoint["champion_adapter"],
        "working_adapter": checkpoint["working_adapter"],
    }
    checkpoint["last_round"] = record
    checkpoint["pending"] = None
    retirement_queue = checkpoint.get("adapter_retirement_queue", ())
    checkpoint["adapter_retirement_queue"] = list(dict.fromkeys([
        *retirement_queue, *sorted(former - protected_adapters(checkpoint)),
    ]))
    safe_save(options.work_dir / "checkpoint.json", checkpoint)
    safe_save(options.work_dir / "receipts" / f"round-{pending['number']:06d}.json", record)
    retire_old_adapters(options.work_dir, checkpoint)
    return record


def run_round(options, checkpoint, sample):
    number = checkpoint["next_round"]
    round_name = f"round-{number:06d}"
    output = options.work_dir / "runs" / round_name
    if output.exists():
        raise FileExistsError(f"Training output already exists: {output}")
    log = options.work_dir / "logs" / f"{round_name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    pending = {
        "number": number,
        "started_utc": utc(),
        "output": str(output),
        "log": str(log),
        "base_adapter": checkpoint["working_adapter"],
        "baseline_adapter": checkpoint["champion_adapter"],
    }
    checkpoint["next_round"] += 1
    checkpoint["pending"] = pending
    safe_save(options.work_dir / "checkpoint.json", checkpoint)
    command = [
        sys.executable, "-X", "utf8", "-B", "-u", "-m", "qwen_rl.structural_train",
        "--data-root", str(options.data_root), "--output", str(output), "--model", str(options.model),
        "--steps", str(options.steps), "--seed", str((options.seed + number) % 2**32),
        "--benchmark", str(options.work_dir / "benchmark.json"), "--round-index", str(number),
    ]
    if pending["base_adapter"]:
        command.extend(["--adapter", pending["base_adapter"]])
    if pending["baseline_adapter"]:
        command.extend(["--baseline-adapter", pending["baseline_adapter"]])
    started = time.monotonic()
    with log.open("xb") as stream, ChildJob() as job:
        process = subprocess.Popen(
            command, cwd=ROOT, env=child_environment(options.gpu), stdout=stream, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
        )
        try:
            job.assign(process)
        except OSError:
            process.kill()
            process.wait(timeout=10)
            raise
        outcome = "completed"
        gpu_low_checks = 0
        monitor_failures = 0
        resource_error = None
        while process.poll() is None:
            elapsed = time.monotonic() - started
            action = control(options.work_dir)
            if action == "stop":
                outcome = "stopped"
            elif elapsed >= options.round_timeout:
                outcome = "round_timeout"
            elif sample["ram_used_gib"] >= options.ram_limit_gib:
                outcome = "host_memory_limit"
            elif gpu_low_checks >= 2:
                outcome = "gpu_memory_limit"
            elif monitor_failures >= 3:
                outcome = "resource_monitor_unavailable"
            if outcome != "completed":
                job.terminate()
                process.wait(timeout=10)
                break
            write_status(
                options, checkpoint, "pausing" if action == "pause" else "training", active_round=pending,
                child_pid=process.pid, elapsed_seconds=round(elapsed, 1),
                resources=sample, resource_error=resource_error,
            )
            try:
                process.wait(timeout=POLL_SECONDS)
            except subprocess.TimeoutExpired:
                try:
                    sample = resources(options.gpu)
                    available_gpu = sample["gpu_total_mib"] - sample["gpu_used_mib"]
                    gpu_low_checks = gpu_low_checks + 1 if available_gpu < GPU_STOP_FREE_MIB else 0
                    monitor_failures = 0
                    resource_error = None
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    monitor_failures += 1
                    resource_error = str(error)
    return finalize_round(options, checkpoint, outcome, process.returncode)


def supervise(options):
    if os.name != "nt":
        raise OSError("The local training supervisor requires Windows")
    if options.steps < 1 or options.round_timeout < POLL_SECONDS or options.cooldown < 0:
        raise ValueError("Use positive training steps, a round timeout of at least five seconds, and a nonnegative cooldown")
    if (not math.isfinite(options.ram_limit_gib) or options.ram_limit_gib <= RAM_START_HEADROOM_GIB
            or not math.isfinite(options.max_start_gpu_gib) or options.max_start_gpu_gib <= 0 or options.gpu < 0
            or not math.isfinite(options.min_free_disk_gib) or options.min_free_disk_gib <= 0):
        raise ValueError("Invalid host RAM, GPU or free-disk allowance")
    if not options.data_root.is_dir() or not (options.model / "config.json").is_file():
        raise FileNotFoundError("The verified data root or local Qwen snapshot is missing")
    with worker_lock(options.work_dir) as acquired:
        if not acquired:
            print("A structural training supervisor already owns this work directory.")
            return 0
        checkpoint = read_or(options.work_dir / "checkpoint.json", {
            "format": STATE_FORMAT, "next_round": 0, "working_adapter": None,
            "champion_adapter": None, "pending": None,
        })
        if checkpoint["format"] != STATE_FORMAT:
            raise ValueError("Unsupported structural training checkpoint format")
        for key in ("working_adapter", "champion_adapter"):
            if checkpoint[key] and not adapter_path(checkpoint[key], options.work_dir / "runs"):
                raise ValueError(f"Checkpoint {key} is outside the run directory or incomplete")
        if checkpoint.get("last_round"):
            last = checkpoint["last_round"]
            receipt = options.work_dir / "receipts" / f"round-{last['number']:06d}.json"
            if not receipt.is_file():
                safe_save(receipt, last)
        initialize_adapter_history(options.work_dir, checkpoint)
        if checkpoint["pending"]:
            finalize_round(options, checkpoint, "supervisor_recovered")
        eligible_at = 0
        while True:
            action = control(options.work_dir)
            if action == "stop":
                write_status(options, checkpoint, "stopped")
                return 0
            if action == "pause":
                write_status(options, checkpoint, "paused")
            elif time.monotonic() < eligible_at:
                write_status(options, checkpoint, "cooldown", seconds_remaining=round(eligible_at - time.monotonic()))
            else:
                try:
                    retire_old_adapters(options.work_dir, checkpoint)
                    disk_headroom = free_disk_gib(options.work_dir)
                    sample = resources(options.gpu)
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    write_status(options, checkpoint, "waiting_resources", reason=str(error))
                else:
                    sample["disk_free_gib"] = round(disk_headroom, 3)
                    available_gpu = sample["gpu_total_mib"] - sample["gpu_used_mib"]
                    if disk_headroom < options.min_free_disk_gib:
                        write_status(
                            options, checkpoint, "waiting_resources", resources=sample,
                            reason="Waiting for free disk space before writing another checkpoint",
                        )
                    elif (sample["ram_used_gib"] > options.ram_limit_gib - RAM_START_HEADROOM_GIB
                            or sample["gpu_used_mib"] > options.max_start_gpu_gib * GIB / MIB
                            or available_gpu < 3 * GIB / MIB + GPU_STOP_FREE_MIB):
                        write_status(
                            options, checkpoint, "waiting_resources", resources=sample,
                            reason="Waiting for RAM and GPU headroom before starting the next round",
                        )
                    else:
                        try:
                            run_round(options, checkpoint, sample)
                        except (OSError, subprocess.SubprocessError) as error:
                            if checkpoint["pending"]:
                                finalize_round(options, checkpoint, f"launch or watchdog error: {error}")
                            else:
                                write_status(options, checkpoint, "round_error", reason=str(error))
                        eligible_at = time.monotonic() + options.cooldown
                        continue
            time.sleep(POLL_SECONDS)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "status", "pause", "resume", "stop"):
        command = commands.add_parser(name)
        command.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
        if name == "run":
            command.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
            command.add_argument("--model", type=Path, default=DEFAULT_MODEL)
            command.add_argument("--steps", type=int, default=48)
            command.add_argument("--seed", type=int, default=20261203)
            command.add_argument("--round-timeout", type=int, default=1200)
            command.add_argument("--cooldown", type=int, default=60)
            command.add_argument("--ram-limit-gib", type=float, default=48)
            command.add_argument("--max-start-gpu-gib", type=float, default=7)
            command.add_argument("--min-free-disk-gib", type=float, default=2)
            command.add_argument("--gpu", type=int, default=0)
    options = parser.parse_args(argv)
    options.work_dir = options.work_dir.resolve()
    if options.command == "run":
        options.data_root = options.data_root.resolve()
        options.model = options.model.resolve()
        return supervise(options)
    if options.command != "status":
        action = "run" if options.command == "resume" else options.command
        safe_save(options.work_dir / "control.json", {"action": action, "requested_utc": utc()})
    status = read_or(options.work_dir / "status.json", {"phase": "not_started"})
    print(json.dumps({"control": control(options.work_dir), **status}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
