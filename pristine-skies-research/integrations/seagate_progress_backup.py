"""Write and test-restore a Seagate snapshot of active PAVANA control state."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZipFile

from ps.core import ROOT, digest, save

from . import seagate_offload as storage


RESEARCH = ROOT / "artifacts" / "master_campaign"
DATABASES = (
    storage.WORK / "continuous" / "search.sqlite3",
    storage.WORK / "shape_search" / "search.sqlite3",
    storage.WORK / "wing_3d" / "continuous" / "search.sqlite3",
    RESEARCH / "campaign.sqlite3",
)
CONTROL = (
    storage.BENCHMARK,
    storage.WORK / "continuous" / "status.json",
    storage.WORK / "continuous" / "contract.json",
    storage.WORK / "continuous" / "matched-training-baseline-v1.json",
    storage.WORK / "continuous" / "worker-resources.json",
    storage.WORK / "shape_search" / "status.json",
    storage.WORK / "shape_search" / "contract.json",
    storage.WORK / "wing_3d" / "continuous" / "status.json",
    storage.WORK / "wing_3d" / "continuous" / "reference.json",
    storage.WORK / "pitch_guidance" / "status.json",
    storage.WORK / "native-storage.json",
    RESEARCH / "status.json",
    ROOT / "README.md",
)
STATUS = storage.STATE / "progress-backup.json"
MANIFEST = "pavana-snapshot-manifest.json"


def member_name(path):
    return path.relative_to(storage.WORKSPACE).as_posix()


def check_database(path):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5)) as restored:
        restored.execute("PRAGMA mmap_size=1073741824")
        result = restored.execute("PRAGMA quick_check").fetchall()
        if result != [("ok",)]:
            raise ValueError(f"SQLite restore check failed for {path}: {result[:3]}")


def export_database(source, target):
    storage.ensure_tree(storage.WORKSPACE, source.parent)
    storage.ordinary(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    limit = time.monotonic() + 180

    def progress(status, remaining, total):
        if time.monotonic() > limit:
            raise TimeoutError(f"Snapshot did not finish within 180 seconds: {source}")

    with (closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, timeout=10)) as current,
          closing(sqlite3.connect(target, timeout=10)) as copy):
        if current.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal":
            # Pin a WAL read snapshot so concurrent result/heartbeat writes cannot restart the copy.
            current.execute("BEGIN")
            current.execute("SELECT rootpage FROM sqlite_master LIMIT 1").fetchone()
        current.backup(copy, pages=1024, progress=progress, sleep=.1)
        if current.in_transaction:
            current.rollback()
        copy.execute("PRAGMA journal_mode=DELETE")


def capture_files(api, stage):
    files = {}
    for source in DATABASES:
        name = member_name(source)
        target = stage / name
        export_database(source, target)
        files[name] = target
    sources = list(CONTROL) + [ROOT / "run.py"]
    sources.extend(ROOT.glob("Run-*.ps1"))
    sources.extend((ROOT / "integrations").glob("*.py"))
    for source in sources:
        if not source.is_file():
            if source == storage.BENCHMARK:
                raise FileNotFoundError(source)
            continue
        storage.ensure_tree(storage.WORKSPACE, source.parent)
        storage.ordinary(source)
        name = member_name(source)
        target = stage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with api.open(source) as (current, _), target.open("xb") as destination:
            shutil.copyfileobj(current, destination, 1024 * 1024)
        files[name] = target
    return files


def verify_restore(archive, files, staged):
    sqlite_names = {member_name(path) for path in DATABASES}
    with ZipFile(archive) as zipped:
        if set(zipped.namelist()) != {*files, MANIFEST} or json.loads(zipped.read(MANIFEST)) != files:
            raise ValueError("The snapshot manifest does not match its archive")
        for index, (name, metadata) in enumerate(files.items()):
            if zipped.getinfo(name).file_size != metadata["bytes"]:
                raise ValueError(f"Snapshot length changed: {name}")
            with zipped.open(name) as member:
                if name not in sqlite_names:
                    verified = hashlib.file_digest(member, "sha256").hexdigest()
                else:
                    recovered = staged / f"sqlite-restored-{index}.db"
                    with recovered.open("xb") as destination:
                        shutil.copyfileobj(member, destination, 1024 * 1024)
                    verified = digest(recovered)
                    check_database(recovered)
                if verified != metadata["sha256"]:
                    raise ValueError(f"Snapshot digest changed: {name}")


def backup(api, drive):
    storage.archive_root(api, drive)
    if shutil.disk_usage(drive).free < storage.MIN_SSD_FREE + 4 * storage.GIB:
        raise RuntimeError("Seagate has insufficient snapshot headroom")
    if digest(storage.BENCHMARK) != storage.BENCHMARK_SHA:
        raise ValueError("Physical benchmark fingerprint changed")
    target = storage.ensure_tree(drive, drive / "PAVANA-Archive" / "Research" / "progress-snapshots", create=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    final = target / f"pavana-live-state-{stamp}.zip"
    with tempfile.TemporaryDirectory(prefix="pavana-stage-", dir=target) as temporary:
        stage = Path(temporary).resolve(strict=True)
        if stage.parent != target.resolve(strict=True):
            raise RuntimeError("Snapshot staging left the verified Seagate directory")
        files = capture_files(api, stage)
        manifest = {name: {"bytes": path.stat().st_size, "sha256": digest(path)}
                    for name, path in sorted(files.items())}
        archive = stage / "preview.zip"
        with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=1) as zipped:
            for name, path in sorted(files.items()):
                zipped.write(path, name)
            zipped.writestr(MANIFEST, json.dumps(manifest, sort_keys=True))
        verify_restore(archive, manifest, stage)
        archive_sha = digest(archive)
        storage.archive_root(api, drive)
        archive.rename(final)
        if digest(final) != archive_sha:
            raise RuntimeError("Snapshot digest changed after publication")
        receipt = {
            "phase": "verified", "verified_utc": storage.utc(), "archive": str(final),
            "bytes": final.stat().st_size, "sha256": archive_sha, "members_verified": len(manifest),
            "sqlite_restore_checks": len(DATABASES), "benchmark_sha256": storage.BENCHMARK_SHA,
        }
        storage.write_json_durable(final.with_suffix(".json"), receipt)
        save(STATUS, receipt)
        print(json.dumps(receipt), flush=True)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, default=Path("D:/"))
    args = parser.parse_args()
    api = storage.WindowsFiles()
    api.lower_priority()
    storage.ensure_tree(storage.WORKSPACE, storage.STATE, create=True)
    try:
        backup(api, args.drive)
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
        previous = json.loads(STATUS.read_bytes()) if STATUS.is_file() else None
        failure = {"phase": "retry_needed", "updated_utc": storage.utc(), "detail": str(error)}
        if previous:
            failure["last_success"] = previous if previous["phase"] == "verified" else previous.get("last_success")
        save(STATUS, failure)
        print(json.dumps(failure), flush=True)
        raise


if __name__ == "__main__":
    main()
