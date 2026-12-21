"""Start the frozen A-71 3D search in a dedicated interpreter."""

import hashlib
from pathlib import Path
import sys

import integrations


STUDY_SHA256 = "1b1614d42bfa715b1b1f70b1c2f89310c17252fc12c9d3099d891a6937ecc3e4"
PROTOCOL = Path(__file__).resolve().parent / "wing_search_protocols" / "e7314b62"


def use_normal_io_priority():
    """Undo the Task Scheduler's low I/O hint for this dedicated worker."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    try:
        native = ctypes.WinDLL("ntdll")
        query = native.NtQueryInformationProcess
        update = native.NtSetInformationProcess
    except AttributeError:
        return
    args = (wintypes.HANDLE, wintypes.ULONG, ctypes.c_void_p, wintypes.ULONG)
    query.argtypes = (*args, ctypes.POINTER(wintypes.ULONG))
    update.argtypes = args
    process = kernel.GetCurrentProcess()
    io_priority = wintypes.ULONG()
    # ProcessIoPriority (33) reports an IO_PRIORITY_HINT. Only promote a
    # low hint to IoPriorityNormal (2); continue with the current hint on error.
    if query(process, 33, ctypes.byref(io_priority), ctypes.sizeof(io_priority), None) == 0 and io_priority.value < 2:
        io_priority.value = 2
        update(process, 33, ctypes.byref(io_priority), ctypes.sizeof(io_priority))


def main(argv=None):
    # Imported drivers keep a reference to the study module. Install the search
    # path before any driver imports so native solves and threaded replays agree.
    args = sys.argv[1:] if argv is None else argv
    if sys.platform == "win32" and "--normal-priority" in args:
        from .wing_search_resources import use_normal_windows_priority
        use_normal_windows_priority()
        use_normal_io_priority()
    if "integrations.vspaero_airfoil_study" in sys.modules:
        raise RuntimeError("The frozen wing search requires a fresh interpreter")
    source = PROTOCOL / "vspaero_airfoil_study.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != STUDY_SHA256:
        raise RuntimeError("The frozen A-71 study driver failed its SHA-256 check")
    integrations.__path__ = [str(PROTOCOL), *integrations.__path__]
    from . import vspaero_airfoil_study as study
    if Path(study.__file__).resolve() != source:
        raise RuntimeError("The A-71 worker imported an unexpected study driver")
    from .wing_search_continuous import main as search
    return search(argv)


if __name__ == "__main__":
    raise SystemExit(main())
