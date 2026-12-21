"""Lossless, hash-checked compaction of cold VSPAERO replay evidence on NTFS."""

import argparse
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

from ps.core import digest, save

from . import seagate_offload as offload


TARGET_FILES = ("wing.vsp3", "point.vspgeom", "point.history", "console.log")
COMPRESSED = 0x800
BACKUP_SEMANTICS = 0x02000000
OPEN_REPARSE_POINT = 0x00200000
FSCTL_SET_COMPRESSION = 0x9C040
COMPRESSION_FORMAT_DEFAULT = 1
STATE = offload.STATE / "compaction.json"
LOCK = offload.STATE / "compaction.lock"


class CompressionWindowsFiles(offload.WindowsFiles):
    def __init__(self):
        super().__init__()
        self.api.DeviceIoControl.argtypes = (
            wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
            ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p,
        )
        self.api.DeviceIoControl.restype = wintypes.BOOL
        self.api.GetCompressedFileSizeW.argtypes = (wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD))
        self.api.GetCompressedFileSizeW.restype = wintypes.DWORD

    def allocation(self, path):
        high = wintypes.DWORD()
        ctypes.set_last_error(0)
        low = self.api.GetCompressedFileSizeW(str(path), ctypes.byref(high))
        if low == 0xFFFFFFFF and ctypes.get_last_error():
            raise ctypes.WinError(ctypes.get_last_error())
        return (high.value << 32) | low

    @contextmanager
    def writable_handle(self, path, directory=False):
        flags = OPEN_REPARSE_POINT | (BACKUP_SEMANTICS if directory else 0)
        # Exclude competing writers, deletes and renames while preserving read-only access.
        handle = self.api.CreateFileW(str(path), 0xC0000000, 1, None, 3, flags, None)
        if handle in (None, ctypes.c_void_p(-1).value):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield handle
        finally:
            self.api.CloseHandle(handle)

    def compress_handle(self, handle):
        algorithm = ctypes.c_ushort(COMPRESSION_FORMAT_DEFAULT)
        returned = wintypes.DWORD()
        if not self.api.DeviceIoControl(handle, FSCTL_SET_COMPRESSION, ctypes.byref(algorithm),
                                      ctypes.sizeof(algorithm), None, 0, ctypes.byref(returned), None):
            raise ctypes.WinError(ctypes.get_last_error())

    def compact_file(self, path, expected, initial):
        before = self.allocation(path)
        with self.writable_handle(path) as handle:
            with self.open(path) as (source, _):
                if offload.fingerprint(os.fstat(source.fileno())) != offload.fingerprint(initial):
                    return None
                if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                    raise ValueError(f"Replay digest mismatch before compaction: {path}")
                self.compress_handle(handle)
                source.seek(0)
                if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                    raise RuntimeError(f"Replay digest mismatch after compaction: {path}")
        info = offload.ordinary(path)
        if not getattr(info, "st_file_attributes", 0) & COMPRESSED:
            raise RuntimeError(f"Missing NTFS compressed flag: {path}")
        return max(0, before - self.allocation(path))


def roots(api):
    """Mark only specified solver output roots for inherited NTFS compression."""
    changed = []
    for lane in (*offload.LANES, Path("wing_3d/continuous")):
        path = offload.ensure_tree(offload.WORKSPACE, offload.WORK / lane / "native")
        info = offload.ordinary(path, True)
        if not getattr(info, "st_file_attributes", 0) & COMPRESSED:
            with api.writable_handle(path, directory=True) as handle:
                api.compress_handle(handle)
            if not getattr(offload.ordinary(path, True), "st_file_attributes", 0) & COMPRESSED:
                raise RuntimeError(f"Missing inherited compression flag: {path}")
        changed.append(str(path))
    return changed


@contextmanager
def lock(api):
    with LOCK.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"C")
            handle.flush()
        handle.seek(0)
        try:
            api.crt.locking(handle.fileno(), api.crt.LK_NBLCK, 1)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            handle.seek(0)
            api.crt.locking(handle.fileno(), api.crt.LK_UNLCK, 1)


def immutable_files(api, lane, trial, cutoff):
    if not offload.LANES[lane].fullmatch(trial):
        raise ValueError("Invalid compaction trial identifier")
    case = offload.ensure_tree(offload.WORKSPACE, offload.WORK / lane / "native" / trial)
    for solve in case.iterdir():
        if not offload.SOLVE_ID.fullmatch(solve.name):
            continue
        offload.ordinary(solve, True)
        for attempt in solve.iterdir():
            if not offload.ATTEMPT.fullmatch(attempt.name):
                continue
            offload.ordinary(attempt, True)
            receipt = attempt / "result.json"
            if not receipt.is_file() or offload.ordinary(receipt).st_mtime >= cutoff:
                continue
            record = json.loads(offload.read_shared(api, receipt))
            pins = record.get("files")
            if record.get("status") != "accepted" or not isinstance(pins, dict):
                continue
            for name in TARGET_FILES:
                if name not in pins or not isinstance(pins[name], str) or not re.fullmatch("[0-9a-f]{64}", pins[name]):
                    continue
                path = attempt / name
                if not path.is_file():
                    continue
                info = offload.ordinary(path)
                if info.st_size >= 8192 and info.st_mtime < cutoff and not getattr(info, "st_file_attributes", 0) & COMPRESSED:
                    yield path, pins[name], info


def compact_snapshot(api, snapshot, args):
    lanes = list(offload.LANES)
    cursors = snapshot.setdefault("cursors", {})
    deadline = time.monotonic() + args.seconds
    cutoff = time.time() - offload.AGE_SECONDS
    for turn in range(len(lanes)):
        index = (snapshot.get("next_lane", 0) + turn) % len(lanes)
        lane = lanes[index]
        cursor = cursors.get(lane)
        keep = offload.protected(api, lane)
        for generation, trial in offload.candidates(lane):
            if cursor and (generation, trial) <= tuple(cursor):
                continue
            if time.monotonic() >= deadline:
                snapshot["next_lane"] = (index + 1) % len(lanes)
                return "checkpointed"
            if shutil.disk_usage(offload.WORKSPACE).free >= args.target_gib * offload.GIB:
                return "storage_target_met"
            if trial not in keep:
                try:
                    for path, sha, info in immutable_files(api, lane, trial, cutoff):
                        try:
                            recovered = api.compact_file(path, sha, info)
                        except OSError:
                            continue
                        if recovered is not None:
                            snapshot["verified_files"] += 1
                            snapshot["estimated_recovered_bytes"] += recovered
                except OSError:
                    pass
            cursors[lane] = [generation, trial]
            if snapshot["verified_files"] - snapshot["last_report_files"] >= 256:
                publish(snapshot, "compacting")
        cursors.pop(lane, None)
    return "cold_scan_complete"


def publish(snapshot, phase):
    snapshot.update(phase=phase, updated_utc=offload.utc(),
                    c_free_gib=round(shutil.disk_usage(offload.WORKSPACE).free / offload.GIB, 3),
                    last_report_files=snapshot["verified_files"])
    save(STATE, snapshot)
    print(json.dumps(snapshot, ensure_ascii=True), flush=True)


def run(api, args):
    if digest(offload.BENCHMARK) != offload.BENCHMARK_SHA:
        raise ValueError("Benchmark identity differs from the approved native contract")
    offload.ensure_tree(offload.WORKSPACE, offload.STATE, create=True)
    with lock(api) as acquired:
        if not acquired:
            return
        snapshot = json.loads(STATE.read_bytes()) if STATE.is_file() else {
            "verified_files": 0, "estimated_recovered_bytes": 0, "last_report_files": 0,
        }
        snapshot["roots"] = roots(api)
        before = shutil.disk_usage(offload.WORKSPACE).free
        if before >= args.trigger_gib * offload.GIB or args.mark_only:
            publish(snapshot, "inherited_compression_ready")
            return
        if before >= 26 * offload.GIB:
            api.lower_priority()
        publish(snapshot, "compacting")
        try:
            phase = compact_snapshot(api, snapshot, args)
        except (OSError, RuntimeError, ValueError) as error:
            snapshot["detail"] = str(error)
            publish(snapshot, "blocked")
            raise
        snapshot.pop("detail", None)
        publish(snapshot, phase)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mark-only", action="store_true")
    parser.add_argument("--seconds", type=int, default=180)
    parser.add_argument("--trigger-gib", type=int, default=28)
    parser.add_argument("--target-gib", type=int, default=36)
    args = parser.parse_args()
    if not 24 <= args.trigger_gib < args.target_gib or not 1 <= args.seconds <= 1800:
        parser.error("Use 24 <= trigger < target and a batch duration of 1 to 1800 seconds")
    run(CompressionWindowsFiles(), args)


if __name__ == "__main__":
    main()
