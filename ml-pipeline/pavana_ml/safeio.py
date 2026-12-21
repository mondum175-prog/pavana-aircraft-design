"""Crash-safe JSON writes.

The original structural trainer died on ``PermissionError [WinError 5]`` when
``os.replace`` raced an antivirus/backup reader holding status.json open. Every
state write in the rebuild goes through here: write a sibling temp file, fsync,
then replace with bounded retry. A status write that still cannot land is
reported to the caller instead of killing a long run.
"""
import json
import os
import time
import uuid
from pathlib import Path


def atomic_replace(source, destination, retry_seconds=30.0):
    deadline = time.monotonic() + retry_seconds
    delay = 0.025
    while True:
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(delay)
            delay = min(0.5, delay * 2)


def save_json(path, value, *, retry_seconds=30.0, required=True):
    """Atomically write JSON. Returns True on success.

    With ``required=False`` a persistent sharing violation returns False (the
    previous committed file stays intact) so a progress write never stops a run.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{uuid.uuid4().hex}")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        atomic_replace(temporary, path, retry_seconds)
        return True
    except PermissionError:
        if required:
            raise
        return False
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def load_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        if default is None:
            raise
        return default
