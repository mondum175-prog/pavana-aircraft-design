"""Offload replay-redundant products of finished native VSPAERO trials."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, closing, contextmanager
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import time
import uuid
from zipfile import ZIP_DEFLATED, ZipFile

from ps.core import digest, save


WORKSPACE = Path(__file__).resolve().parents[3]
WORK = WORKSPACE / "work" / "airfoil_tandem"
STATE = WORKSPACE / "work" / "pavana_seagate_offload"
BENCHMARK = WORKSPACE / "outputs" / "Pristine_Skies_Benchmark" / "benchmark.v1.json"
BENCHMARK_SHA = "7a289e2a62f1f328b9ddbaaabe91e27f00d5b6a9335149cf78842f0ecf4504ae"
SEAGATE_VOLUME = r"\\?\Volume{0187bef6-0000-0000-0000-100000000000}" + "\\"
SEAGATE_PATH = ("PAVANA-Archive", "solver", "continuous-offload-v1")
LANES = {"continuous": re.compile(r"wing-[0-9a-f]{14}"),
         "shape_search": re.compile(r"shape-[0-9a-f]{18}")}
CASE_ID = re.compile(r"(?<![\w-])(?:wing-[0-9a-f]{14}|shape-[0-9a-f]{18})(?![\w-])")
SOLVE_ID = re.compile(r"[0-9a-f]{20}")
ATTEMPT = re.compile(r"attempt-\d{3,}")
PRODUCTS = ("point.adb", "point.lod")
TERMINAL = ("matched", "not_matched")
GIB = 1024**3
AGE_SECONDS = 2 * 3600
RECENT_CASES = 1500
LEADER_CASES = 64
CASE_BATCH = 128
MAX_BATCH_BYTES = 128 * 1024**2
MIN_SSD_FREE = 16 * GIB
BLOCK = 1024 * 1024
MANIFEST = "pavana-offload-manifest.json"


def utc():
    return datetime.now(timezone.utc).isoformat()


def ordinary(path, is_directory=False):
    info = path.lstat()
    kind = stat.S_ISDIR if is_directory else stat.S_ISREG
    if not kind(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise ValueError(f"Unexpected file or redirected path: {path}")
    return info


def ensure_tree(anchor, path, create=False):
    cursor = anchor
    ordinary(cursor, True)
    for part in path.relative_to(anchor).parts:
        cursor /= part
        if create:
            cursor.mkdir(exist_ok=True)
        ordinary(cursor, True)
    return cursor


def fingerprint(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@dataclass(frozen=True)
class CandidateFile:
    source: Path
    relative: str
    trial: str
    identity: tuple[int, ...]

    @property
    def size(self):
        return self.identity[2]


class WindowsFiles:
    def __init__(self):
        if os.name != "nt":
            raise RuntimeError("This offloader requires Windows volume and file-handle checks.")
        import msvcrt

        self.crt = msvcrt
        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        self.api.GetVolumeNameForVolumeMountPointW.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD)
        self.api.GetVolumeNameForVolumeMountPointW.restype = wintypes.BOOL
        self.api.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
        self.api.CreateFileW.restype = wintypes.HANDLE
        self.api.CloseHandle.argtypes = (wintypes.HANDLE,)
        self.api.CloseHandle.restype = wintypes.BOOL
        self.api.SetFileInformationByHandle.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID,
                                                        wintypes.DWORD)
        self.api.SetFileInformationByHandle.restype = wintypes.BOOL
        self.api.GetCurrentProcess.restype = wintypes.HANDLE
        self.api.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        self.api.SetPriorityClass.restype = wintypes.BOOL

    def lower_priority(self):
        self.api.SetPriorityClass(self.api.GetCurrentProcess(), 0x4000)

    def volume(self, drive):
        observed = ctypes.create_unicode_buffer(200)
        if not self.api.GetVolumeNameForVolumeMountPointW(str(drive), observed, len(observed)):
            raise ctypes.WinError(ctypes.get_last_error())
        return observed.value

    @contextmanager
    def open(self, path, *, retire=False, stable=False):
        # Read live JSON with FILE_SHARE_DELETE so atomic status publishes can proceed.
        # Retirement handles exclude other writers/deleters and address precisely the opened file.
        access = 0x80000000 | (0x10000 if retire else 0)
        share = 1 if retire or stable else 7
        handle = self.api.CreateFileW(str(path), access, share, None, 3, 0x00200000, None)
        if handle in (None, ctypes.c_void_p(-1).value):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            descriptor = self.crt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except BaseException:
            self.api.CloseHandle(handle)
            raise
        with os.fdopen(descriptor, "rb") as stream:
            yield stream, handle

    def delete_when_closed(self, handle):
        disposition = wintypes.BOOL(1)
        if not self.api.SetFileInformationByHandle(handle, 4, ctypes.byref(disposition), ctypes.sizeof(disposition)):
            raise ctypes.WinError(ctypes.get_last_error())


def read_shared(api, path):
    with api.open(path) as (stream, _):
        return stream.read().decode("utf-8-sig")


def archive_root(api, drive, *, create=False):
    if drive != Path(drive.anchor) or not drive.is_absolute():
        raise ValueError("Supply the root of the Seagate drive, such as D:/")
    if api.volume(drive).casefold() != SEAGATE_VOLUME.casefold():
        raise ValueError("The configured drive is not the previously verified Seagate volume.")
    target = drive.joinpath(*SEAGATE_PATH)
    if create:
        return ensure_tree(drive, target, create=True)
    cursor = drive
    for part in SEAGATE_PATH:
        cursor /= part
        if cursor.exists():
            ordinary(cursor, True)
    return target


def read_database(lane):
    return closing(sqlite3.connect((WORK / lane / "search.sqlite3").as_uri() + "?mode=ro", uri=True, timeout=5))


def protected(api, lane):
    state = read_shared(api, WORK / lane / "status.json")
    snapshot = json.loads(state)
    if "active" not in snapshot or "best_drag" not in snapshot:
        raise ValueError(f"Unexpected shape of the {lane} status file.")
    wing_reference = read_shared(api, WORK / "wing_3d" / "continuous" / "reference.json")
    references = set(CASE_ID.findall(state)) | set(CASE_ID.findall(wing_reference))
    with read_database(lane) as db:
        references.update(row[0] for row in db.execute(
            "SELECT id FROM trials ORDER BY generation DESC, id DESC LIMIT ?", (RECENT_CASES,)))
        for restriction, params in (("", ()), (" AND pitch <= ?", (0.005,))):
            references.update(row[0] for row in db.execute(
                "SELECT id FROM trials WHERE state='matched' AND score IS NOT NULL" + restriction
                + " ORDER BY score, id LIMIT ?", (*params, LEADER_CASES)))
    return references


def candidates(lane):
    native = ensure_tree(WORKSPACE, WORK / lane / "native")
    present = {entry.name for entry in os.scandir(native)
               if LANES[lane].fullmatch(entry.name) and entry.is_dir(follow_symlinks=False)}
    source_filter = " AND source <> 'prior-native'" if lane == "continuous" else ""
    with read_database(lane) as db:
        rows = db.execute(
            "SELECT generation, id FROM trials WHERE state IN (?, ?)" + source_filter
            + " ORDER BY generation,id", TERMINAL).fetchall()
    return [row for row in rows if row[1] in present]


def trial_files(api, lane, trial, cutoff):
    if not LANES[lane].fullmatch(trial):
        raise ValueError(f"Invalid {lane} trial ID: {trial}")
    case = ensure_tree(WORKSPACE, WORK / lane / "native" / trial)
    for solve in case.iterdir():
        if not SOLVE_ID.fullmatch(solve.name):
            continue
        ordinary(solve, True)
        for attempt in solve.iterdir():
            if not ATTEMPT.fullmatch(attempt.name):
                continue
            ordinary(attempt, True)
            candidates_here = [attempt / name for name in PRODUCTS if (attempt / name).exists()]
            if not candidates_here:
                continue
            receipt = attempt / "result.json"
            if not receipt.is_file() or ordinary(receipt).st_mtime > cutoff:
                continue
            record = json.loads(read_shared(api, receipt))
            pins = record.get("files")
            if record.get("status") != "accepted" or not isinstance(pins, dict):
                continue
            if not {"point.history", "point.polar", "point.vspaero", "point.vspgeom", "wing.vsp3"} <= pins.keys():
                continue
            for path in candidates_here:
                info = ordinary(path)
                if path.name not in pins and info.st_size and info.st_mtime < cutoff:
                    yield CandidateFile(path, path.relative_to(WORKSPACE).as_posix(), trial, fingerprint(info))


def batch_plan(api, lane, rows, cursor, maximum_cases=CASE_BATCH):
    keep = protected(api, lane)
    cutoff = time.time() - AGE_SECONDS
    files, size, scanned = [], 0, 0
    position = cursor
    for generation, trial in rows:
        if cursor and (generation, trial) <= tuple(cursor):
            continue
        additions = []
        if trial not in keep:
            try:
                additions = list(trial_files(api, lane, trial, cutoff))
            except (OSError, ValueError):
                # Active Windows handles or mismatched evidence leave the source in place.
                additions = []
        trial_bytes = sum(item.size for item in additions)
        if files and (size + trial_bytes > MAX_BATCH_BYTES):
            return files, position
        files.extend(additions)
        size += trial_bytes
        position = [generation, trial]
        if additions:
            scanned += 1
        if scanned >= maximum_cases:
            return files, position
    return files, None


def write_json_durable(path, value):
    pending = path.with_name(f".{path.name}.{uuid.uuid4().hex}.pending")
    try:
        with pending.open("x", encoding="utf-8") as output:
            json.dump(value, output, indent=2, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def readback(path, members):
    with ZipFile(path, "r") as zipped:
        if zipped.namelist() != [m["path"] for m in members] + [MANIFEST]:
            raise ValueError("Seagate ZIP contents do not match the transfer manifest.")
        if json.loads(zipped.read(MANIFEST)) != members:
            raise ValueError("Seagate ZIP manifest changed during transfer.")
        for member in members:
            with zipped.open(member["path"]) as restored:
                if (zipped.getinfo(member["path"]).file_size != member["size"]
                        or hashlib.file_digest(restored, "sha256").hexdigest() != member["sha256"]):
                    raise ValueError(f"Seagate read-back mismatch: {member['path']}")


def readback_retained(item, member):
    info = os.fstat(item.fileno())
    return (fingerprint(info) == tuple(member["fingerprint"])
            and not getattr(info, "st_file_attributes", 0) & 0x400
            and hashlib.file_digest(item, "sha256").hexdigest() == member["sha256"])


def retire(api, drive, lane, members):
    keep = protected(api, lane)
    removed = 0
    for member in members:
        archive_root(api, drive)
        if member["trial"] in keep:
            continue
        source = WORKSPACE / member["path"]
        expected = WORK / lane / "native" / member["trial"]
        if not source.is_relative_to(expected) or source.name not in PRODUCTS:
            raise ValueError("Archive member escaped the approved native solver products.")
        try:
            ensure_tree(WORKSPACE, source.parent)
            ordinary(source)
            with api.open(source, retire=True) as (stream, handle):
                if readback_retained(stream, member):
                    api.delete_when_closed(handle)
                    removed += 1
        except OSError:
            # An open Windows file is retained. Its archive remains a valid recovery copy.
            continue
    return removed


def archive_batch(api, drive, lane, files):
    destination = archive_root(api, drive, create=True)
    if shutil.disk_usage(drive).free < MIN_SSD_FREE + sum(item.size for item in files):
        raise RuntimeError("Seagate free space is below the offload reserve.")
    key = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex
    final = destination / f"{lane}-{key}.zip"
    pending = final.with_suffix(".zip.pending")
    members = []
    try:
        with ZipFile(pending, "x", compression=ZIP_DEFLATED, compresslevel=1) as zipped:
            for item in files:
                with ExitStack() as sources:
                    try:
                        source, _ = sources.enter_context(api.open(item.source))
                    except OSError:
                        continue
                    info = os.fstat(source.fileno())
                    if fingerprint(info) != item.identity or getattr(info, "st_file_attributes", 0) & 0x400:
                        continue
                    sha = hashlib.sha256()
                    with zipped.open(item.relative, "w", force_zip64=True) as output:
                        while chunk := source.read(BLOCK):
                            sha.update(chunk)
                            output.write(chunk)
                    if fingerprint(os.fstat(source.fileno())) != item.identity:
                        raise ValueError(f"An archive source changed during copying: {item.relative}")
                    members.append({"path": item.relative, "sha256": sha.hexdigest(), "size": item.size,
                                    "trial": item.trial, "fingerprint": list(item.identity)})
            zipped.writestr(MANIFEST, json.dumps(members, sort_keys=True))
        if not members:
            return 0, 0, None
        with pending.open("r+b") as file:
            os.fsync(file.fileno())
        archive_root(api, drive)
        os.replace(pending, final)
        receipt_path = final.with_suffix(".json")
        # Keep the verified archive and persisted receipt immutable through local retirement.
        with api.open(final, stable=True) as (published, _):
            readback(published, members)
            published.seek(0)
            receipt = {"schema": 1, "status": "verified_before_cleanup", "archive": final.name,
                       "archive_sha256": hashlib.file_digest(published, "sha256").hexdigest(),
                       "utc": utc(), "verified_files": len(members),
                       "original_bytes": sum(member["size"] for member in members)}
            write_json_durable(receipt_path, receipt)
            with api.open(receipt_path, stable=True) as (stored, _):
                if json.load(stored) != receipt:
                    raise ValueError("Seagate receipt failed its read-back check.")
                removed = retire(api, drive, lane, members)
        receipt.update(status="complete", retired_files=removed)
        write_json_durable(receipt_path, receipt)
        return len(members), removed, final
    finally:
        # Never search for or delete a prior process's pending archive.
        # This path is a unique staging filename created by this operation.
        if pending.exists():
            archive_root(api, drive)
            ordinary(pending)
            pending.unlink()


def read_status():
    try:
        return json.loads((STATE / "status.json").read_bytes())
    except FileNotFoundError:
        return {}


def report(snapshot, phase, detail=None):
    snapshot.update(phase=phase, updated_utc=utc(),
                    c_free_gib=round(shutil.disk_usage(WORKSPACE).free / GIB, 3), detail=detail)
    save(STATE / "status.json", snapshot)
    print(json.dumps(snapshot, ensure_ascii=True), flush=True)


@contextmanager
def one_worker(api):
    # Task Scheduler also ignores duplicate starts. The file lock covers manual commands.
    with (STATE / "worker.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            api.crt.locking(lock.fileno(), api.crt.LK_NBLCK, 1)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            lock.seek(0)
            api.crt.locking(lock.fileno(), api.crt.LK_UNLCK, 1)


def run(api, args):
    STATE.mkdir(exist_ok=True)
    ensure_tree(WORKSPACE, STATE)
    with one_worker(api) as locked:
        if not locked:
            return
        state = read_status()
        state["trigger_gib"], state["target_gib"] = args.trigger_gib, args.target_gib
        free = shutil.disk_usage(WORKSPACE).free
        if free >= args.target_gib * GIB or (free > args.trigger_gib * GIB and not state.get("draining")):
            state["draining"] = False
            report(state, "idle")
            return
        state["draining"] = True
        try:
            archive_root(api, args.drive)
        except (ValueError, OSError) as failure:
            report(state, "waiting_for_seagate", str(failure))
            return
        if digest(BENCHMARK) != BENCHMARK_SHA:
            report(state, "blocked", "Benchmark identity differs from the approved offload contract.")
            return
        urgent = free < max(26, args.trigger_gib - 2) * GIB
        if not urgent:
            api.lower_priority()
        state["priority_policy"] = "normal" if urgent else "below_normal"
        cursors = state.setdefault("cursors", {})
        rows = {lane: candidates(lane) for lane in LANES}
        complete = set()
        report(state, "offloading")
        try:
            lane_order = list(LANES)
            start_at = state.get("next_lane", 0)
            for turn in range(args.max_batches):
                lane_index = (start_at + turn) % len(lane_order)
                lane = lane_order[lane_index]
                if lane in complete:
                    continue
                files, position = batch_plan(api, lane, rows[lane], cursors.get(lane))
                if files:
                    verified, retired, archive = archive_batch(api, args.drive, lane, files)
                    state["verified_files"] = state.get("verified_files", 0) + verified
                    state["retired_files"] = state.get("retired_files", 0) + retired
                    state["last_archive"] = str(archive) if archive is not None else state.get("last_archive")
                if position is None:
                    complete.add(lane)
                cursors[lane] = position
                if shutil.disk_usage(WORKSPACE).free >= args.target_gib * GIB:
                    state["draining"] = False
                    report(state, "restored_headroom")
                    return
                state["next_lane"] = (lane_index + 1) % len(lane_order)
                report(state, "offloading")
                if len(complete) == len(LANES):
                    report(state, "waiting_for_cold_evidence", "The protected candidates and replay evidence remain local.")
                    return
            report(state, "offload_batch_budget_reached")
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as failure:
            report(state, "retrying", str(failure))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--plan", action="store_true")
    parser.add_argument("--drive", type=Path, default=Path("D:/"))
    parser.add_argument("--trigger-gib", default=28, type=int)
    parser.add_argument("--target-gib", default=36, type=int)
    parser.add_argument("--max-batches", default=24, type=int)
    args = parser.parse_args()
    if not (24 <= args.trigger_gib < args.target_gib and 1 <= args.max_batches <= 256):
        parser.error("Require 24 <= trigger < target and 1 to 256 offload batches per invocation.")
    api = WindowsFiles()
    if args.plan:
        target = archive_root(api, args.drive)
        lanes = {}
        for lane in LANES:
            rows = candidates(lane)
            files, _ = batch_plan(api, lane, rows, None, maximum_cases=4)
            lanes[lane] = {"terminal_candidate_directories": len(rows), "eligible_sample_files": len(files),
                           "eligible_sample_bytes": sum(item.size for item in files)}
        print(json.dumps({"dry_run": True, "seagate_destination": str(target), "lanes": lanes,
                          "trigger_gib": args.trigger_gib, "target_gib": args.target_gib,
                          "benchmark_matches": digest(BENCHMARK) == BENCHMARK_SHA}, indent=2))
    else:
        run(api, args)


if __name__ == "__main__":
    main()

