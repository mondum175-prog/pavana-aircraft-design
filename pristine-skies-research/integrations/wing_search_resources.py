"""Admit A-71 3D native solves within the workstation's physical memory budget."""

from contextlib import contextmanager
import ctypes
from pathlib import Path
import sys
from threading import Condition


PHYSICAL_LIMIT_BYTES = 48_000_000_000
STARTUP_RESERVE_BYTES = 1_000_000_000
SLOT_LIMITS = {"coarse": 1, "fine": 2}
CHECK_SECONDS = .5


class BudgetStopped(RuntimeError):
    """An operator stopped a native solve before it was admitted."""


class MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint32), ("load_pct", ctypes.c_uint32),
        ("physical_total", ctypes.c_uint64), ("physical_available", ctypes.c_uint64),
        ("pagefile_total", ctypes.c_uint64), ("pagefile_available", ctypes.c_uint64),
        ("virtual_total", ctypes.c_uint64), ("virtual_available", ctypes.c_uint64),
        ("virtual_extended_available", ctypes.c_uint64),
    ]


def use_normal_windows_priority():
    """Use the ordinary scheduler class for the current native worker."""
    from ctypes import wintypes

    system = ctypes.WinDLL("kernel32", use_last_error=True)
    system.GetCurrentProcess.restype = wintypes.HANDLE
    system.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    system.SetPriorityClass.restype = wintypes.BOOL
    if not system.SetPriorityClass(system.GetCurrentProcess(), 0x20):
        raise ctypes.WinError(ctypes.get_last_error())


def physical_memory():
    """Return host physical total and available bytes."""
    if sys.platform == "win32":
        probe = ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
        probe.argtypes = (ctypes.POINTER(MemoryStatus),)
        probe.restype = ctypes.c_int
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not probe(ctypes.byref(status)):
            raise ctypes.WinError(ctypes.get_last_error())
        total, available = status.physical_total, status.physical_available
    elif sys.platform.startswith("linux"):
        fields = {}
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            field, _, value = line.partition(":")
            if field in ("MemTotal", "MemAvailable"):
                fields[field] = int(value.split()[0]) * 1024
        total = fields.get("MemTotal", 0)
        available = fields.get("MemAvailable", -1)
    else:
        raise OSError("No supported physical memory probe on this operating system")
    if total <= 0 or available < 0 or available > total:
        raise OSError("Physical memory probe returned an invalid reading")
    return total, available


class NativeBudget:
    """Share one instance across the 3D launcher threads only."""

    def __init__(self, state_dir, *, stop_requested=None):
        self.state_dir = Path(state_dir)
        self.stop_requested = stop_requested
        self._condition = Condition()
        self._active = dict.fromkeys(SLOT_LIMITS, 0)
        self._waiting = dict.fromkeys(SLOT_LIMITS, 0)

    def _snapshot(self):
        active_total = sum(self._active.values())
        try:
            total, available = physical_memory()
            used = total - available
            error = None
        except (OSError, ValueError) as exc:
            total = available = used = None
            error = str(exc)
        next_reserved = STARTUP_RESERVE_BYTES * (active_total + 1)
        return {
            "physical_total_bytes": total,
            "physical_available_bytes": available,
            "physical_used_bytes": used,
            "physical_limit_bytes": PHYSICAL_LIMIT_BYTES,
            "startup_reserve_bytes": STARTUP_RESERVE_BYTES,
            "startup_reserved_if_admitted_bytes": next_reserved,
            "memory_allows_next": used is not None and used + next_reserved <= PHYSICAL_LIMIT_BYTES,
            "memory_probe_error": error,
            "slot_limits": {**SLOT_LIMITS, "total": sum(SLOT_LIMITS.values())},
            "active": {**self._active, "total": active_total},
            "waiting": {**self._waiting, "total": sum(self._waiting.values())},
        }

    def snapshot(self):
        with self._condition:
            return self._snapshot()

    def _stopped(self, callback):
        return ((self.state_dir / "STOP").exists()
                or (self.stop_requested is not None and self.stop_requested())
                or (callback is not None and callback()))

    @contextmanager
    def reserve(self, kind="coarse", *, stop_requested=None):
        """Wait for a role slot and startup headroom, then release it even on failure."""
        if kind not in SLOT_LIMITS:
            raise ValueError("Native role must be coarse or fine")
        with self._condition:
            self._waiting[kind] += 1
            try:
                while True:
                    if self._stopped(stop_requested):
                        raise BudgetStopped("Native solve was stopped before admission")
                    if self._active[kind] < SLOT_LIMITS[kind] and self._snapshot()["memory_allows_next"]:
                        self._active[kind] += 1
                        break
                    self._condition.wait(timeout=CHECK_SECONDS)
            finally:
                self._waiting[kind] -= 1
        try:
            yield
        finally:
            with self._condition:
                self._active[kind] -= 1
                self._condition.notify_all()

