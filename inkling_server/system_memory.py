"""Read Windows memory headroom without initializing CUDA."""

import ctypes
import sys


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint32),
        ("memory_load", ctypes.c_uint32),
        ("physical_total", ctypes.c_uint64),
        ("physical_available", ctypes.c_uint64),
        ("page_total", ctypes.c_uint64),
        ("page_available", ctypes.c_uint64),
        ("virtual_total", ctypes.c_uint64),
        ("virtual_available", ctypes.c_uint64),
        ("extended_virtual_available", ctypes.c_uint64),
    ]


def _read_windows_memory():
    status = _MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("Could not read Windows memory status")
    return status


def system_memory():
    if sys.platform != "win32":
        return None
    try:
        status = _read_windows_memory()
    except OSError:
        return None
    gib = 1024 ** 3
    return {
        "physical_available_gib": round(status.physical_available / gib, 2),
        "physical_total_gib": round(status.physical_total / gib, 2),
        "commit_available_gib": round(status.page_available / gib, 2),
    }
