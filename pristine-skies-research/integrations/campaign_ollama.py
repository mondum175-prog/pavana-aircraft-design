"""Recover only PAVANA's pinned, local Windows Ollama installation."""

from contextlib import closing, contextmanager
import ctypes
from ctypes import wintypes
import hashlib
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import time

from ps.core import digest, read, save


HOST, PORT = "127.0.0.1", 11435
INSTALLATION_BIND = "127.0.0.1:11434"
CHAT_ENDPOINT = f"http://{HOST}:{PORT}/api/chat"
RECEIPT = Path("work/ollama_setup_2026-12-01/installation_provenance.json")
RECEIPT_SHA256 = "beb2ea9770a12140446368cb9408a68af97d4ac0a0c3be582c5c40e440607b52"
TAG = "4b-instruct-2507-q4_K_M"
MODELS = {
    f"qwen3:{TAG}": (
        f"library/qwen3/{TAG}",
        "6214d088d3846e16c9fe00adcbabdbfddc61ce4a70daacc46cb2310c38603054",
        "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0",
    ),
    f"huihui_ai/qwen3-abliterated:{TAG}": (
        f"huihui_ai/qwen3-abliterated/{TAG}",
        "47342ed6546c7fd80a9b909679ddd7cb0404669ae6c3b88ab90d30500fd59b6a",
        "826762c481c98d1bafaf17c1f8e91f657a4f0e016615e609a7f95f2ea40060f7",
    ),
}
STATE_NAME = "ollama-recovery.json"
COOLDOWN_S = 45
ATTEMPT_CAP = 3
READINESS_TIMEOUT_S = 12


class OllamaReadinessTimeout(TimeoutError):
    """A loopback readiness check took too long to make a model decision."""


def installation(workspace):
    raw = (workspace / RECEIPT).read_bytes()
    if hashlib.sha256(raw).hexdigest() != RECEIPT_SHA256:
        raise ValueError("Ollama installation provenance differs from its pinned receipt")
    receipt = json.loads(raw)
    exe = Path(receipt["executable_path"])
    if (receipt["local_bind"] != INSTALLATION_BIND or receipt["cloud_enabled"] is not False
            or receipt["authenticode_status"] != "Valid" or not exe.is_absolute()):
        raise ValueError("Ollama installation does not match the verified local-only settings")
    return exe.resolve(strict=True), receipt


def pending_catalog():
    root = Path.home() / ".ollama" / "models"
    for name, (relative, local_hash, _tag_hash) in MODELS.items():
        raw = (root / "manifests" / "registry.ollama.ai" / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != local_hash:
            raise ValueError(f"Local manifest changed for {name}")
        manifest = json.loads(raw)
        for layer in (manifest["config"], *manifest["layers"]):
            checksum = layer["digest"]
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", checksum):
                raise ValueError(f"Unexpected local blob reference for {name}")
            blob = root / "blobs" / checksum.replace(":", "-", 1)
            if blob.stat().st_size != layer["size"]:
                raise ValueError(f"Local blob size differs from its manifest for {name}")
    return root


def listeners_for_port():
    """Return only the Windows listener addresses and owners for the fixed port."""
    api = ctypes.WinDLL("iphlpapi").GetExtendedTcpTable
    api.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD), wintypes.BOOL, wintypes.DWORD,
        ctypes.c_int, wintypes.DWORD,
    ]
    api.restype = wintypes.DWORD
    result = []
    for family, layout in ((socket.AF_INET, "<I4sI4sII"), (socket.AF_INET6, "<16sII16sIIII")):
        row_parser = struct.Struct(layout)
        size = wintypes.DWORD()
        # GetExtendedTcpTable with TCP_TABLE_OWNER_PID_LISTENER=3.
        error = api(None, ctypes.byref(size), False, family, 3, 0)
        if error != 122 or not 4 <= size.value <= 8 * 1024 * 1024:
            raise OSError(f"Could not size the Windows TCP listener table (code {error})")
        size.value += 1024
        rows = ctypes.create_string_buffer(size.value)
        error = api(rows, ctypes.byref(size), False, family, 3, 0)
        if error:
            raise OSError(f"Could not read the Windows TCP listener table (code {error})")
        count, = struct.unpack_from("<I", rows)
        if 4 + count * row_parser.size > len(rows):
            raise ValueError("Windows gave an incomplete TCP listener table")
        for row in row_parser.iter_unpack(memoryview(rows)[4:4 + count * row_parser.size]):
            address = row[1] if family == socket.AF_INET else row[0]
            port, pid = row[2], row[-1]
            if socket.ntohs(port & 0xffff) == PORT:
                result.append((socket.inet_ntop(family, address), pid))
    return result


def process_image(pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
    ]
    kernel.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        if ctypes.get_last_error() == 87:  # No such PID.
            return None
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        buffer = ctypes.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(buffer))
        if not kernel.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        return Path(buffer.value).resolve()
    finally:
        kernel.CloseHandle(handle)


def local_json(path):
    try:
        with closing(HTTPConnection(HOST, PORT, timeout=READINESS_TIMEOUT_S)) as connection:
            connection.request("GET", path)
            response = connection.getresponse()
            if response.status != 200:
                raise ValueError(f"Local Ollama endpoint {path} returned HTTP {response.status}")
            body = response.read(65537)
            if len(body) > 65536:
                raise ValueError("Local Ollama response exceeded the readiness limit")
            value = json.loads(body)
            if not isinstance(value, dict):
                raise ValueError(f"Local Ollama endpoint {path} returned an invalid JSON object")
            return value
    except TimeoutError as error:
        raise OllamaReadinessTimeout(
            f"Local Ollama readiness timed out on {path} after {READINESS_TIMEOUT_S} seconds"
        ) from error


def ready_listener(exe, receipt, listeners):
    if len(listeners) != 1 or listeners[0][0] != HOST:
        raise ValueError(f"Port {PORT} has a conflicting or non-IPv4-loopback listener")
    pid = listeners[0][1]
    if process_image(pid) != exe:
        raise ValueError(f"Port {PORT} is owned by a different process")
    if local_json("/api/version")["version"] != receipt["release_tag"].removeprefix("v"):
        raise ValueError("Local Ollama version does not match the verified installation")
    catalog = {item["name"]: item["digest"] for item in local_json("/api/tags")["models"]}
    if any(catalog.get(name) != tag_hash for name, (_, _, tag_hash) in MODELS.items()):
        raise ValueError("Local Ollama catalog is missing a pinned model or has a different model digest")
    if listeners_for_port() != listeners:
        raise ValueError("Ollama listener changed during the readiness check")
    return pid


@contextmanager
def startup_lease(directory):
    import msvcrt

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "ollama-recovery.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def spawn(exe, model_dir, directory):
    env = {name: value for name, value in os.environ.items()
           if not name.upper().startswith("OLLAMA_")
           and name.upper() not in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"}}
    env.update({
        "OLLAMA_HOST": f"{HOST}:{PORT}", "OLLAMA_NO_CLOUD": "1",
        "OLLAMA_MODELS": str(model_dir), "OLLAMA_CONTEXT_LENGTH": "4096",
        "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_MAX_LOADED_MODELS": "1",
    })
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = subprocess.SW_HIDE
    with (directory / "ollama-recovery.log").open("ab") as log:
        child = subprocess.Popen(
            [str(exe), "serve"], cwd=exe.parent, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, close_fds=True,
            startupinfo=startup, creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    return child.pid


def ensure_local_ollama(workspace: Path, state_dir: Path) -> str | None:
    """Verify the listener or return a hold. Raise transient probe timeouts for prompt retry."""
    if os.name != "nt":
        return "Local Ollama recovery is configured only for the verified Windows installation."
    try:
        exe, receipt = installation(workspace)
        with startup_lease(state_dir) as acquired:
            if not acquired:
                return "Another worker is checking local Ollama startup."
            listeners = listeners_for_port()
            state_path = state_dir / STATE_NAME
            state = read(state_path) if state_path.is_file() else {}
            attempts = state.get("attempts", 0)
            if listeners:
                pid = ready_listener(exe, receipt, listeners)
                if attempts:
                    save(state_path, {"attempts": 0, "last_ready_at": time.time(), "ready_pid": pid})
                return None

            if state.get("pending_pid") and process_image(state["pending_pid"]) == exe:
                return f"Recovered Ollama PID {state['pending_pid']} is running but has not opened its local listener."
            if attempts >= ATTEMPT_CAP:
                return "Ollama recovery reached its three-attempt limit. Inspect ollama-recovery.log or start the verified service."
            now = time.time()
            if now - state.get("last_attempt_at", 0) < COOLDOWN_S:
                return "Waiting for the local Ollama recovery cooldown."
            if digest(exe) != receipt["executable_sha256"]:
                raise ValueError("Ollama executable differs from its verified hash")
            models = pending_catalog()
            # Recheck after disk verification so a manually started listener is never replaced.
            if listeners_for_port():
                return f"Port {PORT} became occupied during the local Ollama startup check."
            attempt = {"attempts": attempts + 1, "last_attempt_at": now}
            save(state_path, attempt)
            pid = spawn(exe, models, state_dir)
            save(state_path, attempt | {"pending_pid": pid})
            return f"Started verified local Ollama as PID {pid}; waiting for the loopback listener."
    except OllamaReadinessTimeout:
        raise
    except (OSError, HTTPException, ValueError, KeyError, TypeError) as error:
        return f"Local Ollama recovery held: {error}"
