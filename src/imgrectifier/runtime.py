import json
import threading
from pathlib import Path

import numpy as np

from ._threads import cpu_resources
from .models import resolve

try:
    import onnxruntime as ort
except ImportError as error:
    raise ImportError("imgrectifier needs onnxruntime (CPU) or onnxruntime-gpu (CUDA): pip install imgrectifier[cpu] or imgrectifier[gpu]") from error

if hasattr(ort, "set_default_logger_severity"):
    ort.set_default_logger_severity(3)

_shared_allocator = {"registered": False}
_allocator_lock = threading.Lock()


def shared_cpu_allocator():
    with _allocator_lock:
        if not _shared_allocator["registered"]:
            try:
                memory = ort.OrtMemoryInfo("Cpu", ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR, 0, ort.OrtMemType.DEFAULT)
                ort.create_and_register_allocator(memory, ort.OrtArenaCfg(0, -1, -1, -1))
                _shared_allocator["registered"] = True
            except Exception:
                _shared_allocator["registered"] = None
        return bool(_shared_allocator["registered"])


def load_pipeline_config(models_dir):
    return json.loads((Path(models_dir) / "pipeline.json").read_text())


def preload_cuda_libraries():
    preload = getattr(ort, "preload_dlls", None)
    if preload is None:
        return
    try:
        preload()
    except Exception:
        pass


def resolve_device(device):
    available = ort.get_available_providers()
    if device in (None, "auto"):
        return "cuda" if "CUDAExecutionProvider" in available else "cpu"
    if device == "cuda" and "CUDAExecutionProvider" not in available:
        raise RuntimeError("CUDA requested but onnxruntime has no CUDAExecutionProvider (pip install imgrectifier[gpu])")
    if device not in ("cpu", "cuda"):
        raise ValueError(f"unknown device {device!r}, use 'auto', 'cpu' or 'cuda'")
    return device


class ModelRunner:
    def __init__(self, models_dir=None, device="auto", low_memory=False, threads=None, gpu_id=0, tf32=True):
        self.models_dir = resolve(models_dir)
        self.config = load_pipeline_config(self.models_dir)
        self.device = resolve_device(device)
        if self.device == "cuda":
            preload_cuda_libraries()
        self.low_memory = low_memory
        self.threads = threads
        self.gpu_id = gpu_id
        self.tf32 = tf32
        self.sessions = {}
        self.lock = threading.Lock()
        self.logical_cpus, self.physical_cores = cpu_resources()

    def files(self):
        models = self.config["models"]
        names = dict(models["geometry"])
        members = names.pop("members", [])
        names.update(models["classifiers"])
        for index, file_name in enumerate(members):
            names[f"member{index}"] = file_name
        for index, file_name in enumerate(models.get("refiners", [])):
            names[f"refiner{index}"] = file_name
        return names

    def has(self, name):
        return name in self.files()

    def session_options(self):
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        if self.threads:
            options.intra_op_num_threads = self.threads
        elif self.device == "cpu":
            options.intra_op_num_threads = max(1, min(16, self.physical_cores))
        else:
            options.intra_op_num_threads = 2
        if self.low_memory:
            options.enable_cpu_mem_arena = False
            options.enable_mem_pattern = False
        elif self.device == "cpu" and shared_cpu_allocator():
            options.add_session_config_entry("session.use_env_allocators", "1")
        return options

    def providers(self):
        if self.device != "cuda":
            return ["CPUExecutionProvider"]
        cuda = {
            "device_id": self.gpu_id,
            "use_tf32": int(self.tf32),
            "cudnn_conv_algo_search": "EXHAUSTIVE",
            "do_copy_in_default_stream": 1,
        }
        if self.low_memory:
            cuda.update({
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_use_max_workspace": 0,
                "cudnn_conv_algo_search": "HEURISTIC",
            })
        return [("CUDAExecutionProvider", cuda), "CPUExecutionProvider"]

    def session(self, name):
        with self.lock:
            session = self.sessions.get(name)
            if session is None:
                if self.low_memory:
                    group = name.startswith("refiner")
                    self.sessions = {key: value for key, value in self.sessions.items() if group and key.startswith("refiner")}
                path = self.models_dir / self.files()[name]
                session = ort.InferenceSession(str(path), sess_options=self.session_options(), providers=self.providers())
                self.sessions[name] = session
            return session

    def release(self, name=None):
        with self.lock:
            if name is None:
                self.sessions.clear()
            else:
                self.sessions.pop(name, None)

    def run(self, name, batch):
        batch = np.ascontiguousarray(batch, dtype=np.float32)
        if batch.ndim == 3:
            batch = batch[None]
        session = self.session(name)
        input_name = session.get_inputs()[0].name
        if len(batch) == 1 or self.device == "cuda":
            return session.run(None, {input_name: batch})
        parts = [session.run(None, {input_name: batch[index:index + 1]}) for index in range(len(batch))]
        return [np.concatenate([part[output] for part in parts]) for output in range(len(parts[0]))]

    def run_feed(self, name, feed):
        return self.session(name).run(None, feed)

    def run_feeds(self, jobs):
        return [self.session(name).run(None, feed) for name, feed in jobs]

    def warmup(self, names=None):
        for name in names or self.files():
            session = self.session(name)
            feed = {}
            for inp in session.get_inputs():
                shape = [dim if isinstance(dim, int) and dim > 0 else 1 for dim in inp.shape]
                feed[inp.name] = np.zeros(shape, dtype=np.float32)
            session.run(None, feed)
