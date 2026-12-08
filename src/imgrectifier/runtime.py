import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ._threads import cpu_resources
from .models import resolve

try:
    import onnxruntime as ort
except ImportError as error:
    raise ImportError("imgrectifier needs onnxruntime (CPU) or onnxruntime-gpu (CUDA): pip install imgrectifier[cpu] or imgrectifier[gpu]") from error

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
        self.logical_cpus, physical_cores = cpu_resources()
        if low_memory:
            self.cpu_workers = 1
        elif self.device == "cpu":
            self.cpu_workers = max(1, min(4, physical_cores // 4))
        else:
            self.cpu_workers = int(os.environ.get("IMGRECTIFIER_GPU_WORKERS", "4"))
        self.pool = ThreadPoolExecutor(self.cpu_workers) if self.cpu_workers > 1 else None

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
        concurrent = self.device == "cpu" and self.cpu_workers > 1
        options.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED if concurrent
                                            else ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
        options.log_severity_level = 3
        options.add_session_config_entry("session.intra_op.allow_spinning", "1" if concurrent else "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        if self.threads:
            options.intra_op_num_threads = self.threads
        elif self.device == "cpu":
            options.intra_op_num_threads = max(1, self.logical_cpus // self.cpu_workers)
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
        cuda = {"device_id": self.gpu_id, "use_tf32": int(self.tf32), "cudnn_conv_algo_search": "EXHAUSTIVE"}
        if self.low_memory:
            cuda.update({"arena_extend_strategy": "kSameAsRequested", "cudnn_conv_use_max_workspace": 0,
                         "cudnn_conv_algo_search": "HEURISTIC"})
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
        if len(batch) == 1:
            return session.run(None, {"image": batch})
        if self.pool is not None:
            parts = list(self.pool.map(lambda index: session.run(None, {"image": batch[index:index + 1]}), range(len(batch))))
        else:
            parts = [session.run(None, {"image": batch[index:index + 1]}) for index in range(len(batch))]
        return [np.concatenate([part[output] for part in parts]) for output in range(len(parts[0]))]

    def run_feeds(self, jobs):
        runs = [(self.session(name), feed) for name, feed in jobs]
        if self.pool is not None and len(runs) > 1:
            return list(self.pool.map(lambda job: job[0].run(None, job[1]), runs))
        return [session.run(None, feed) for session, feed in runs]

    def mesh(self, name, batch):
        aspect, mesh = self.run(name, batch)
        return aspect, mesh

    def mesh_many(self, jobs):
        singles = []
        for job, (name, batch) in enumerate(jobs):
            batch = np.ascontiguousarray(batch, dtype=np.float32)
            batch = batch[None] if batch.ndim == 3 else batch
            singles += [(job, name, batch[index:index + 1]) for index in range(len(batch))]
        sessions = {name: self.session(name) for _, name, _ in singles}

        def execute(single):
            return sessions[single[1]].run(None, {"image": single[2]})

        outputs = list(self.pool.map(execute, singles)) if self.pool is not None else [execute(single) for single in singles]
        results = []
        for job in range(len(jobs)):
            parts = [output for (owner, _, _), output in zip(singles, outputs) if owner == job]
            results.append(tuple(np.concatenate([part[index] for part in parts]) for index in range(len(parts[0]))))
        return results

    def warmup(self, names=None):
        dummy = np.zeros((1, 3, 448, 448), np.float32)
        for name in names or self.files():
            if name.startswith("refiner"):
                self.run_feeds([(name, {"rectified": dummy, "flow": np.zeros((1, 2, 448, 448), np.float32)})])
            else:
                self.run(name, dummy)
