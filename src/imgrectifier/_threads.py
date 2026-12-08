import contextlib
import ctypes
import math
import os
import sys
import threading

_controls = None
_cpu_cache = {}


def _cgroup_quota():
    try:
        with open("/proc/self/cgroup") as cgroup:
            paths = [line.strip().split(":", 2)[2] for line in cgroup if line.startswith("0::")]
    except OSError:
        return None
    relative = paths[0] if paths else "/"
    limits = []
    while True:
        try:
            with open(f"/sys/fs/cgroup{relative.rstrip('/')}/cpu.max") as quota_file:
                quota, period = quota_file.read().split()[:2]
            if quota != "max":
                limits.append(math.ceil(int(quota) / int(period)))
        except (OSError, ValueError):
            pass
        if relative in ("", "/"):
            break
        relative = relative.rsplit("/", 1)[0] or "/"
    return min(limits) if limits else None


def _allowed_cpus():
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return list(range(os.cpu_count() or 1))


def _physical_cores(cpus):
    cores = set()
    for cpu in cpus:
        try:
            with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/core_id") as core_file:
                core = core_file.read().strip()
            with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id") as package_file:
                package = package_file.read().strip()
        except OSError:
            return None
        cores.add((package, core))
    return len(cores) or None


def cpu_resources():
    if not _cpu_cache:
        cpus = _allowed_cpus()
        logical = len(cpus)
        physical = _physical_cores(cpus) or max(1, logical // 2)
        quota = _cgroup_quota()
        if quota:
            logical, physical = max(1, min(logical, quota)), max(1, min(physical, quota))
        _cpu_cache.update(logical=logical, physical=physical)
    return _cpu_cache["logical"], _cpu_cache["physical"]


def default_native_threads():
    configured = int(os.environ.get("IMGRECTIFIER_THREADS", "0"))
    return configured or min(16, cpu_resources()[0])


def _loaded_libraries():
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/maps") as maps:
                return {line.split()[-1] for line in maps if ".so" in line and "/" in line}
        except OSError:
            return set()
    return set()


def _find_controls():
    controls = []
    for path in _loaded_libraries():
        name = path.rsplit("/", 1)[-1].lower()
        if "openblas" not in name:
            continue
        try:
            library = ctypes.CDLL(path)
        except OSError:
            continue
        for prefix in ("scipy_openblas", "openblas"):
            for suffix in ("64_", ""):
                getter = getattr(library, f"{prefix}_get_num_threads{suffix}", None)
                setter = getattr(library, f"{prefix}_set_num_threads{suffix}", None)
                if getter is not None and setter is not None:
                    getter.restype = ctypes.c_int
                    setter.argtypes = [ctypes.c_int]
                    controls.append((getter, setter))
                    break
            else:
                continue
            break
    return controls


def blas_controls():
    global _controls
    if _controls is None:
        import numpy as np
        np.dot(np.ones((2, 2)), np.ones((2, 2)))
        _controls = _find_controls()
    return _controls


_lock = threading.Lock()
_state = {"depth": 0, "previous": []}


@contextlib.contextmanager
def limited_blas(threads=1):
    controls = blas_controls()
    with _lock:
        if _state["depth"] == 0:
            _state["previous"] = [getter() for getter, _ in controls]
            for _, setter in controls:
                setter(threads)
        _state["depth"] += 1
    try:
        yield
    finally:
        with _lock:
            _state["depth"] -= 1
            if _state["depth"] == 0:
                for (_, setter), value in zip(controls, _state["previous"]):
                    setter(value)
