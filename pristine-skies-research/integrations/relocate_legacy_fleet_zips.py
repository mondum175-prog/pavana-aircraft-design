"""Verify and relocate completed legacy Fleet ZIPs while preserving their Windows paths."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import time
from uuid import uuid4
from zipfile import ZipFile

from . import seagate_offload as storage


FLEET = storage.WORKSPACE / "outputs" / "Pristine_Skies_Fleet" / "runs"
ALLOWED = ("fleet_v4", "path_v1", "iterative_v1", "sim_v1")
CHUNK = 1024 * 1024
MIN_AGE = 3 * 24 * 3600


def refuse_active_fleet():
    command = ("$current = $PID; Get-CimInstance Win32_Process | Where-Object {"
               "$_.ProcessId -ne $current -and $_.Name -match '^(pythonw?|vspscript|vspaero)\\.exe$' -and "
               "$_.CommandLine -match 'Pristine_Skies_Fleet|fleet_autonomous'} | "
               "Select-Object -ExpandProperty ProcessId")
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                            check=True, capture_output=True, text=True, timeout=20)
    if result.stdout.strip():
        raise RuntimeError("A legacy Fleet process still owns its archive directory")


def capture(api, source, destination):
    with api.open(source, stable=True) as (input_file, _):
        initial = storage.fingerprint(os.fstat(input_file.fileno()))
        current_hash = hashlib.sha256()
        if destination.is_file():
            current = hashlib.file_digest(input_file, "sha256").hexdigest()
        else:
            pending = destination.with_name(f".{destination.name}.{uuid4().hex}.pending")
            try:
                with pending.open("xb") as output_file:
                    while data := input_file.read(CHUNK):
                        current_hash.update(data)
                        output_file.write(data)
                    output_file.flush()
                    os.fsync(output_file.fileno())
                pending.rename(destination)
            finally:
                if pending.exists():
                    pending.unlink()
            current = current_hash.hexdigest()
        if storage.fingerprint(os.fstat(input_file.fileno())) != initial:
            raise RuntimeError(f"Source changed during backup: {source}")
    storage.ordinary(destination)
    with api.open(destination, stable=True) as (backup, _):
        if hashlib.file_digest(backup, "sha256").hexdigest() != current:
            raise RuntimeError(f"Backup digest differs: {destination}")
        backup.seek(0)
        with ZipFile(backup) as compressed:
            if not compressed.infolist():
                raise ValueError(f"Empty archive: {source}")
    return {"name": source.name, "bytes": initial[2], "sha256": current, "fingerprint": list(initial)}


def is_junction(path):
    try:
        return getattr(path.lstat(), "st_reparse_tag", 0) == 0xA0000003
    except FileNotFoundError:
        return False


def junction(link, target):
    system_root = Path(os.environ["SystemRoot"])
    args = ("$ErrorActionPreference = 'Stop'; New-Item -ItemType Junction "
            "-Path $env:PAVANA_LEGACY_ARCHIVE_LINK -Target $env:PAVANA_LEGACY_ARCHIVE_TARGET | Out-Null")
    subprocess.run([str(system_root / "System32/WindowsPowerShell/v1.0/powershell.exe"),
                    "-NoProfile", "-NonInteractive", "-Command", args], check=True, timeout=15,
                   env={**os.environ, "PAVANA_LEGACY_ARCHIVE_LINK": str(link),
                        "PAVANA_LEGACY_ARCHIVE_TARGET": str(target)}, creationflags=subprocess.CREATE_NO_WINDOW)
    if not is_junction(link) or link.resolve(strict=True) != target:
        raise RuntimeError(f"Junction does not open the verified archive path: {link}")


def entries(path):
    return {entry.name: entry for entry in path.iterdir()}


def remove_verified_staging(api, drive, lane_root, target, receipt, state):
    staged = Path(state["staged_path"])
    if (staged.resolve().parent != lane_root.resolve()
            or not re.fullmatch("archives.retiring-[0-9a-f]{32}", staged.name)):
        raise ValueError("Cold retirement staging path escaped its run directory")
    members = state["members"]
    names = {member["name"] for member in members}
    if (len(names) != len(members) or set(entries(target)) != names
            or any(not name.endswith(".zip") or Path(name).name != name for name in names)):
        raise ValueError("The sealed archive roster differs from the receipt")
    if staged.exists():
        storage.ensure_tree(storage.WORKSPACE, staged)
        if set(entries(staged)) - names:
            raise RuntimeError("Unknown files in the local retirement staging directory")
    for member in members:
        storage.archive_root(api, drive)
        old = staged / member["name"]
        backup = target / member["name"]
        storage.ordinary(backup)
        with api.open(backup, stable=True) as (saved, _):
            if hashlib.file_digest(saved, "sha256").hexdigest() != member["sha256"]:
                raise RuntimeError(f"Seagate digest changed while retiring {member['name']}")
            if not old.exists():
                continue
            storage.ordinary(old)
            with api.open(old, retire=True) as (original, handle):
                if not storage.readback_retained(original, member):
                    raise RuntimeError(f"Original digest changed while retiring {member['name']}")
                api.delete_when_closed(handle)
    if staged.exists():
        staged.rmdir()
    state.update(phase="complete", utc=storage.utc(), files_retired=len(members),
                 logical_bytes_relocated=sum(member["bytes"] for member in members))
    storage.write_json_durable(receipt, state)
    print(json.dumps({k: v for k, v in state.items() if k != "members"}), flush=True)


def relocate(api, drive, lane):
    storage.archive_root(api, drive)
    lane_root = storage.ensure_tree(storage.WORKSPACE, FLEET / lane)
    source = lane_root / "archives"
    target = storage.ensure_tree(drive, drive / "PAVANA-Archive/solver/legacy-fleet-zips" / lane / "archives", create=True)
    receipt = target.parent / "verified-relocation.json"
    if is_junction(source) or (not source.exists() and receipt.is_file()):
        result = json.loads(storage.read_shared(api, receipt))
        if (result["lane"], Path(result["original_path"]), Path(result["seagate_path"])) != (lane, source, target):
            raise ValueError("Archive relocation receipt differs from the current paths")
        if not source.exists():
            staged = Path(result["staged_path"])
            if (result["phase"] != "verified_before_retirement" or not staged.exists()
                    or staged.resolve().parent != lane_root.resolve()
                    or not re.fullmatch("archives.retiring-[0-9a-f]{32}", staged.name)):
                raise ValueError("Missing cold archive path does not have verified recovery staging")
            storage.ensure_tree(storage.WORKSPACE, staged)
            if set(entries(target)) != set(entries(staged)):
                raise ValueError("Cold archive roster changed before recovery")
            junction(source, target)
        if source.resolve(strict=True) != target:
            raise ValueError("Unknown existing legacy archive junction")
        if result["phase"] == "complete":
            if set(entries(target)) != {row["name"] for row in result["members"]}:
                raise ValueError("Seagate archive membership differs after a completed relocation")
            print(json.dumps({k: v for k, v in result.items() if k != "members"}), flush=True)
            return
        if result["phase"] not in {"verified_before_retirement", "retiring_verified_copies"}:
            raise ValueError("Unverified relocation cannot retire any source")
        remove_verified_staging(api, drive, lane_root, target, receipt, result)
        return
    storage.ensure_tree(storage.WORKSPACE, source)
    originals = entries(source)
    if not originals:
        raise ValueError("No eligible legacy archives")
    required = 0
    now = time.time()
    for member in originals.values():
        info = storage.ordinary(member)
        if member.suffix.lower() != ".zip" or now - info.st_mtime < MIN_AGE:
            raise ValueError(f"Unexpected or recently modified archive: {member}")
        if not (target / member.name).is_file():
            required += info.st_size
    if shutil.disk_usage(drive).free < storage.MIN_SSD_FREE + required:
        raise RuntimeError("Seagate has insufficient archive headroom")
    sources = []
    for index, name in enumerate(sorted(originals), 1):
        sources.append(capture(api, originals[name], target / name))
        if index % 128 == 0:
            print(json.dumps({"lane": lane, "files_verified": index, "phase": "copying"}), flush=True)
    if set(entries(target)) != set(originals) or set(entries(source)) != set(originals):
        raise RuntimeError("Archive member roster changed during copy")
    for row in sources:
        if storage.fingerprint(storage.ordinary(source / row["name"])) != tuple(row["fingerprint"]):
            raise RuntimeError("Local file changed after verified copy")
    sample = max(sources, key=lambda x: x["bytes"])
    with ZipFile(target / sample["name"]) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Sampled Seagate restore failed ZIP checks")
    state = {"phase": "verified_before_retirement", "utc": storage.utc(),
             "original_path": str(source), "seagate_path": str(target), "lane": lane,
             "files_verified": len(sources), "zip_restore_sample": sample["name"], "members": sources}
    staged = source.with_name("archives.retiring-" + uuid4().hex)
    if staged.resolve().parent != lane_root.resolve():
        raise ValueError("Cold retirement staging path escaped its run directory")
    state["staged_path"] = str(staged)
    storage.write_json_durable(receipt, state)
    refuse_active_fleet()
    storage.archive_root(api, drive)
    source.rename(staged)
    try:
        junction(source, target)
        if set(entries(source)) != set(originals):
            raise RuntimeError("A restored Fleet archive is missing through the old path")
        with api.open(source / sample["name"], stable=True) as (restored, _):
            if hashlib.file_digest(restored, "sha256").hexdigest() != sample["sha256"]:
                raise RuntimeError("Legacy-path restore digest changed")
    except BaseException:
        if is_junction(source):
            source.rmdir()
        staged.rename(source)
        raise
    state.update(staged_path=str(staged), phase="retiring_verified_copies")
    storage.write_json_durable(receipt, state)
    remove_verified_staging(api, drive, lane_root, target, receipt, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lanes", nargs="+", choices=ALLOWED)
    parser.add_argument("--drive", default=Path("D:/"), type=Path)
    args = parser.parse_args()
    refuse_active_fleet()
    api = storage.WindowsFiles()
    for lane in args.lanes:
        relocate(api, args.drive, lane)


if __name__ == "__main__":
    main()
