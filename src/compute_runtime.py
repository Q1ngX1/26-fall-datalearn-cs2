"""Inspect portable runtime capabilities without loading modeling packages."""

import csv
import ctypes
from importlib import import_module, metadata
import os
import platform
import shutil
import subprocess


def _physical_memory_bytes():
    try:
        if platform.system() == "Windows":

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_uint32),
                    ("memory_load", ctypes.c_uint32),
                    ("total_physical", ctypes.c_uint64),
                    ("available_physical", ctypes.c_uint64),
                    ("total_page_file", ctypes.c_uint64),
                    ("available_page_file", ctypes.c_uint64),
                    ("total_virtual", ctypes.c_uint64),
                    ("available_virtual", ctypes.c_uint64),
                    ("available_extended_virtual", ctypes.c_uint64),
                ]

            status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.total_physical
        elif platform.system() == "Darwin":
            size = ctypes.c_uint64()
            length = ctypes.c_size_t(ctypes.sizeof(size))
            sysctl = ctypes.CDLL(None).sysctlbyname
            if sysctl(b"hw.memsize", ctypes.byref(size), ctypes.byref(length), None, 0) == 0:
                return size.value
        else:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return pages * page_size
    except (AttributeError, OSError, ValueError):
        pass
    return None


def _nvidia_smi_probe():
    executable = shutil.which("nvidia-smi")
    result = {"path": executable, "available": False, "gpus": [], "error": None}
    if executable is None:
        result["error"] = "nvidia-smi was not found on PATH."
        return result

    try:
        query = subprocess.run(
            [
                executable,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        gpus = []
        for name, memory, driver in csv.reader(query.stdout.splitlines(), skipinitialspace=True):
            gpus.append(
                {
                    "name": name.strip(),
                    "memory_total_mib": int(memory) if memory.strip().isdigit() else None,
                    "driver_version": driver.strip(),
                }
            )
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        result["error"] = detail or f"nvidia-smi exited with status {exc.returncode}."
        return result
    except (OSError, subprocess.TimeoutExpired, ValueError, csv.Error) as exc:
        result["error"] = str(exc)
        return result

    result["gpus"] = gpus
    result["available"] = bool(gpus)
    if not gpus:
        result["error"] = "nvidia-smi did not return any GPUs."
    return result


def inspect_runtime():
    """Return a JSON-serializable environment and NVIDIA driver inventory."""
    try:
        xgboost_version = metadata.version("xgboost")
    except metadata.PackageNotFoundError:
        xgboost_version = None
    return {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "cpu": {"processor": platform.processor(), "logical_cores": os.cpu_count()},
        "ram_bytes": _physical_memory_bytes(),
        "nvidia_smi": _nvidia_smi_probe(),
        "xgboost_version": xgboost_version,
    }


def _cuda_unavailable_reason(runtime):
    probe = runtime["nvidia_smi"]
    if not probe["available"]:
        return probe["error"] or "nvidia-smi did not detect a GPU."
    version = runtime["xgboost_version"]
    if version is None:
        return "XGBoost is not installed."
    if version.partition(".")[0].isdigit() and int(version.partition(".")[0]) < 2:
        return f"XGBoost {version} is installed. CUDA device selection requires XGBoost 2 or later."
    try:
        build = import_module("xgboost").build_info()
    except (ImportError, AttributeError, OSError, RuntimeError, ValueError) as exc:
        return f"Could not read XGBoost CUDA build information: {exc}"
    if build.get("USE_CUDA") is not True:
        return "The installed XGBoost build does not report CUDA support."
    return None


def resolve_xgboost_device(requested="auto", runtime=None):
    """Resolve the XGBoost device from driver and build evidence."""
    if requested == "cpu":
        return "cpu"
    if requested not in {"auto", "cuda"}:
        raise ValueError(f"Unknown XGBoost device {requested!r}. Choose auto, cpu, or cuda.")
    reason = _cuda_unavailable_reason(inspect_runtime() if runtime is None else runtime)
    if reason is None:
        return "cuda"
    if requested == "cuda":
        raise RuntimeError(f"CUDA was requested but is unavailable. {reason}")
    return "cpu"
