"""Validate storage roots for new 2D VSPAERO receipts on the registered Seagate."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

from ps.core import digest, save

from . import seagate_offload as storage


DRIVE = Path("D:/")
PREFIX = ("PAVANA-Archive", "solver", "native-active-v1")
MARKER = storage.WORK / "native-storage.json"
CONTRACT = {"schema": 1, "destination": "registered-seagate", "lanes": sorted(storage.LANES)}


def external_case_root(lane, *, create=False):
    """Return a verified persistent root, regardless of the live write setting."""
    if lane not in storage.LANES:
        raise ValueError(f"No external 2D solver root for {lane}")
    try:
        api = storage.WindowsFiles()
        if api.volume(DRIVE).casefold() != storage.SEAGATE_VOLUME.casefold():
            return None
        candidate = DRIVE.joinpath(*PREFIX, lane)
        return storage.ensure_tree(DRIVE, candidate, create=create)
    except (OSError, RuntimeError, ValueError):
        return None


def settings():
    try:
        return json.loads(MARKER.read_bytes())
    except FileNotFoundError:
        return None


def native_case_root(directory):
    """Select the registered drive for new receipts while keeping state on C."""
    directory = Path(directory).resolve(strict=True)
    local = directory / "native"
    lane = directory.name
    if (lane not in storage.LANES or directory != (storage.WORK / lane).resolve()
            or settings() != CONTRACT):
        return local
    external = external_case_root(lane)
    if external is None or shutil.disk_usage(external).free < storage.MIN_SSD_FREE:
        return local
    return external


def accepted_roots(lane):
    """Authorize the exact known legacy directory and verified Seagate lane."""
    if lane not in storage.LANES:
        raise ValueError(f"Unknown two-dimensional solve lane {lane}")
    local = (storage.WORK / lane / "native").resolve()
    external = external_case_root(lane)
    return (local, external) if external is not None else (local,)


def make_external_storage_ready():
    if digest(storage.BENCHMARK) != storage.BENCHMARK_SHA:
        raise RuntimeError("The verified physical benchmark fingerprint changed")
    roots = {lane: external_case_root(lane, create=True) for lane in storage.LANES}
    if any(root is None or shutil.disk_usage(root).free < storage.MIN_SSD_FREE for root in roots.values()):
        raise RuntimeError("The registered Seagate lacks a verified writable solver root and reserve")
    for root in roots.values():
        # A short, self-cleaning write probe is separate from native case and receipt paths.
        with tempfile.TemporaryFile(dir=root) as probe:
            probe.write(b"pavana-native-storage")
            probe.flush()
            probe.seek(0)
            if probe.read() != b"pavana-native-storage":
                raise RuntimeError(f"Registered solver root failed write readback: {root}")
    return roots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--prepare", action="store_true")
    command.add_argument("--enable", action="store_true")
    command.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.prepare or args.enable:
        make_external_storage_ready()
        if args.enable:
            save(MARKER, CONTRACT)
    current = settings()
    data = {
        "enabled": current == CONTRACT,
        "roots": {
            lane: {"active_output": str(native_case_root(storage.WORK / lane)),
                   "authorized_receipts": [str(path) for path in accepted_roots(lane)]}
            for lane in storage.LANES
        },
    }
    print(json.dumps(data, indent=2), flush=True)


if __name__ == "__main__":
    main()
