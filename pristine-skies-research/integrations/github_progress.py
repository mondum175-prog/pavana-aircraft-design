"""Publish verified PAVANA progress to the existing private Pristine Skies archive."""

import argparse
import base64
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import time
from urllib.parse import quote

from ps.core import save
from .github_progress_snapshot import build_snapshot


ROOT = Path(__file__).resolve().parents[3]
ADMIN = ROOT.parents[1] / "2026-11-19/pristine-skies-github-staging/admin"
STATE = ROOT / "work/airfoil_tandem/github_progress"
OWNER = "mondum175-prog"
REPO = f"{OWNER}/pristine-skies"
REPO_ID = 1464822307
OWNER_ID = 318035895
BRANCH = "main"
API_BASE = f"/repos/{REPO}"
REPO_URL = f"https://github.com/{REPO}"
PREFIX = "updates/continuous-airfoil/"
SOURCE = "engineering/current/outputs/Pristine_Skies_Research/"
MAX_FILE_BYTES = 12 * 1024 ** 2
MAX_BATCH_BYTES = 96 * 1024 ** 2
OID = re.compile(r"[0-9a-f]{40}")


class SyncError(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def blob_id(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()


def valid_oid(value):
    if not isinstance(value, str) or OID.fullmatch(value) is None:
        raise SyncError("GitHub returned an invalid object ID")
    return value


def git_support():
    runtime_git = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/native/git/cmd/git.exe"
    desktop = Path.home() / "AppData/Local/GitHubDesktop"
    bundled = sorted(desktop.glob("app-*/resources/app/git/cmd/git.exe"), reverse=True)
    executable = next((path for path in [runtime_git, *bundled] if path.is_file()), None)
    if executable is None or not (ADMIN / "github_publish.py").is_file():
        raise SyncError("The existing Windows Git and Git Credential Manager setup was not found")
    os.environ["PATH"] = str(executable.parent) + os.pathsep + os.environ.get("PATH", "")
    os.environ["GCM_INTERACTIVE"] = "never"
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    sys.path.insert(0, str(ADMIN))
    import github_publish
    from snapshot import detect

    return github_publish, detect


def private_client(api):
    client = api.Client(api.credential())
    if api.check_identity(client) != OWNER_ID:
        raise SyncError("The local GitHub login does not match the existing project owner")
    remote = client.get(API_BASE)
    api.check_repo(remote, REPO_ID)
    if remote.get("default_branch") != BRANCH or remote.get("permissions", {}).get("push") is not True:
        raise SyncError("The verified private repository does not allow publishing to main")
    return client


@contextmanager
def lock(path):
    import msvcrt

    with path.open("a+b") as guard:
        guard.seek(0, os.SEEK_END)
        if guard.tell() == 0:
            guard.write(b"0")
            guard.flush()
        guard.seek(0)
        try:
            msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            guard.seek(0)
            msvcrt.locking(guard.fileno(), msvcrt.LK_UNLCK, 1)


def validate_snapshot(files, detect):
    for name, data in files.items():
        path = PurePosixPath(name)
        if (path.is_absolute() or ".." in path.parts or name != path.as_posix() or "\\" in name
                or len(name) > 350 or not (name.startswith(PREFIX) or name.startswith(SOURCE) or name == "README.md")
                or any(part.startswith(".") for part in path.parts)):
            raise SyncError("Snapshot contains a file outside the approved publication paths")
        if not isinstance(data, bytes) or len(data) > MAX_FILE_BYTES:
            raise SyncError(f"File exceeds the snapshot size limit: {name}")
        if detect(data):
            raise SyncError(f"Snapshot stopped on a credential-pattern match: {name}")


def head(client):
    ref = client.get(API_BASE + f"/git/ref/heads/{BRANCH}")
    if ref.get("ref") != f"refs/heads/{BRANCH}" or ref["object"].get("type") != "commit":
        raise SyncError("GitHub returned an unexpected branch reference")
    commit_id = valid_oid(ref["object"]["sha"])
    info = client.get(API_BASE + f"/git/commits/{commit_id}")
    if info.get("sha") != commit_id:
        raise SyncError("GitHub returned an unexpected main commit")
    return commit_id, valid_oid(info["tree"]["sha"])


class Tree:
    def __init__(self, client, root):
        self.client = client
        self.root = root
        self.cache = {}

    def read(self, sha):
        if sha not in self.cache:
            payload = self.client.get(API_BASE + f"/git/trees/{sha}")
            if payload.get("sha") != sha or payload.get("truncated") is not False:
                raise SyncError("GitHub returned an incomplete directory listing")
            self.cache[sha] = {entry["path"]: entry for entry in payload["tree"]}
        return self.cache[sha]

    def entry(self, name):
        sha = self.root
        *parents, filename = PurePosixPath(name).parts
        for part in parents:
            entry = self.read(sha).get(part)
            if entry is None:
                return None
            if entry.get("type") != "tree":
                raise SyncError(f"Remote directory path conflicts with a file: {part}")
            sha = valid_oid(entry["sha"])
        return self.read(sha).get(filename)

    def changed(self, files):
        changes = {}
        for name, data in files.items():
            entry = self.entry(name)
            if entry and (entry.get("type") != "blob" or entry.get("mode") not in ("100644", "100755")):
                raise SyncError(f"Unexpected remote file type for {name}")
            if not entry or entry["sha"] != blob_id(data):
                changes[name] = (data, entry["mode"] if entry else "100644")
        return changes


def root_link(client, commit):
    entry = client.get(API_BASE + f"/contents/README.md?ref={quote(commit, safe='')}")
    source = base64.b64decode(entry["content"])
    text = source.decode("utf8")
    marker = f"[Continuous A-71 airfoil progress]({PREFIX}README.md)"
    if marker in text:
        return None
    line = marker + " includes matched-lift VSPAERO results and the published benchmark comparisons.\n\n"
    heading = "## Explore the project"
    text = text.replace(heading, line + heading, 1) if heading in text else text.rstrip() + "\n\n" + line
    return text.encode("utf8")


def change_tree(client, root, changes):
    specs, prepared = [], set()
    for name, (data, mode) in changes.items():
        spec = {"path": name, "type": "blob", "mode": mode}
        try:
            text = data.decode("utf-8") if len(data) <= 700_000 and b"\0" not in data else None
        except UnicodeDecodeError:
            text = None
        if text is None:
            oid = blob_id(data)
            if oid not in prepared:
                result = client.change("POST", API_BASE + "/git/blobs", {
                    "encoding": "base64", "content": base64.b64encode(data).decode("ascii"),
                })
                if result.get("sha") != oid:
                    raise SyncError(f"Published blob digest did not match {name}")
                prepared.add(oid)
            spec["sha"] = oid
        else:
            spec["content"] = text
        specs.append(spec)
    result = client.change("POST", API_BASE + "/git/trees", {"base_tree": root, "tree": specs})
    return valid_oid(result["sha"])


def commit_snapshot(api, client, files, detect, check):
    for attempt in range(3):
        base, root = head(client)
        proposed = dict(files)
        link = root_link(client, base)
        if link is not None:
            proposed["README.md"] = link
        validate_snapshot(proposed, detect)
        changes = Tree(client, root).changed(proposed)
        if check or not changes:
            return base, len(changes)
        if sum(len(data) for data, _ in changes.values()) > MAX_BATCH_BYTES:
            raise SyncError("The changed files exceed the configured GitHub batch size")

        updated = change_tree(client, root, changes)
        candidate = client.change("POST", API_BASE + "/git/commits", {
            "message": "Update PAVANA airfoil research progress",
            "tree": updated,
            "parents": [base],
        })
        candidate_id = valid_oid(candidate["sha"])
        if candidate.get("tree", {}).get("sha") != updated or [p["sha"] for p in candidate["parents"]] != [base]:
            raise SyncError("Prepared GitHub commit does not match the verified parent and tree")
        if Tree(client, updated).changed(proposed):
            raise SyncError("Prepared GitHub tree does not match the local snapshot")
        if head(client)[0] != base:
            continue
        try:
            client.change("PATCH", API_BASE + f"/git/refs/heads/{BRANCH}", {"sha": candidate_id, "force": False})
        except api.RequestFailure as error:
            if error.status in {409, 422} and head(client)[0] != base:
                continue
            raise
        actual, committed_tree = head(client)
        if Tree(client, committed_tree).changed(proposed):
            raise SyncError("Remote verification found a difference after publishing")
        return actual, len(changes)
    raise SyncError("Main advanced during publication. The next sync will retry from the new commit.")


def publish(check):
    api, detect = git_support()
    client = private_client(api)
    files = build_snapshot(ROOT)
    if f"{PREFIX}README.md" not in files or not any(name.startswith(SOURCE) for name in files):
        raise SyncError("The local snapshot does not contain both the research index and source code")
    files[f"{PREFIX}checksums.json"] = (json.dumps({
        "schema": 1, "files": {name: {"size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                               for name, data in sorted(files.items())},
    }, indent=2) + "\n").encode("utf-8")
    commit, changed = commit_snapshot(api, client, files, detect, check)
    return {"phase": "checked" if check else "published" if changed else "current",
            "updated_utc": now(), "repository": REPO_URL, "branch": BRANCH, "commit": commit,
            "commit_url": f"{REPO_URL}/commit/{commit}", "changed_files": changed,
            "snapshot_files": len(files), "snapshot_bytes": sum(map(len, files.values())),
            "progress_url": f"{REPO_URL}/tree/{BRANCH}/{PREFIX.rstrip('/')}"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate credentials and inspect changes without publishing")
    args = parser.parse_args(argv)
    STATE.mkdir(parents=True, exist_ok=True)
    with lock(STATE / "sync.lock") as owned:
        if not owned:
            print("Another GitHub progress sync is running.", flush=True)
            return 0
        last_success = STATE / "last-success.json"
        try:
            report = publish(args.check)
        except Exception as error:
            report = {"phase": "pending", "updated_utc": now(), "repository": REPO_URL,
                      "error": str(error), "retry": "The next scheduled cycle will retry."}
            if last_success.is_file():
                report["last_success"] = json.loads(last_success.read_text(encoding="utf8"))
            if not args.check:
                save(STATE / "status.json", report)
            print(json.dumps(report), flush=True)
            return 1
        if not args.check:
            save(last_success, report)
            save(STATE / "status.json", report)
        print(json.dumps(report), flush=True)
        return 0


if __name__ == "__main__":
    sys.exit(main())
