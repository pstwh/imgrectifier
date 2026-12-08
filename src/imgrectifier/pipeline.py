import queue
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import color, orientation, text
from .geometry import GeometryEstimator, output_shape, resize_flow
from ._threads import limited_blas
from .imaging import load_image, to_bytes, unwarp
from .refine import MeshRefiner
from .runtime import ModelRunner


@dataclass
class Result:
    image: np.ndarray
    flow: np.ndarray
    inside: np.ndarray
    orientation: int
    info: dict = field(default_factory=dict)

    def save(self, path, quality=92):
        path = Path(path)
        parameters = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix.lower() in (".jpg", ".jpeg") else []
        if not cv2.imwrite(str(path), cv2.cvtColor(self.image, cv2.COLOR_RGB2BGR), parameters):
            raise ValueError(f"could not write {path}")
        return path

    def to_pil(self):
        from PIL import Image
        return Image.fromarray(self.image)


class Rectifier:
    def __init__(self, device="auto", low_memory=False, models_dir=None, threads=None, output_size=None, gpu_id=0, tf32=True,
                 refine=True):
        self.runner = ModelRunner(models_dir, device=device, low_memory=low_memory, threads=threads, gpu_id=gpu_id, tf32=tf32)
        self.config = dict(self.runner.config)
        if output_size:
            self.config["output_size"] = output_size
        self.geometry_estimator = GeometryEstimator(self.runner, self.config)
        refiner = MeshRefiner(self.runner, self.config)
        self.mesh_refiner = refiner if refine and refiner.available else None

    @property
    def device(self):
        return self.runner.device

    def geometry(self, image):
        return self._estimate(load_image(image))

    def _estimate(self, image):
        geometry = self.geometry_estimator.estimate(image)
        if self.mesh_refiner is not None:
            geometry = self.refine_geometry(image, geometry)
        return geometry

    def refine_geometry(self, image, geometry, iterations=None):
        image = load_image(image)
        refiner = self.mesh_refiner or MeshRefiner(self.runner, self.config)
        flow = refiner.refine(image, geometry.flow, iterations)
        corners = [[round(float(flow[0, y, x]), 4), round(float(flow[1, y, x]), 4)] for y, x in ((0, 0), (0, -1), (-1, -1), (-1, 0))]
        geometry.flow = flow
        geometry.info = dict(geometry.info, refined=True, corners=corners)
        return geometry

    def unwarp(self, image, geometry, output_size=None):
        image = load_image(image)
        out_h, out_w = output_shape(geometry.aspect, output_size or self.config.get("output_size", 1280))
        result, inside = unwarp(image, geometry.flow, out_h, out_w)
        return result, inside, resize_flow(geometry.flow, out_h, out_w)

    def orientation(self, rectified):
        if rectified.dtype == np.uint8:
            rectified = rectified.astype(np.float32) / 255
        return orientation.predict(self.runner, rectified, self.config.get("orientation_confidence", 0.0),
                                   self.config.get("orientation_flip_confidence"))

    def straighten_text(self, image, flow, turns=0):
        image = load_image(image)
        full_h, full_w = image.shape[:2]
        upright = np.ascontiguousarray(np.rot90(flow, -turns, axes=(1, 2)))
        upscale = min(2.0, max(full_h, full_w) / max(upright.shape[-2:]))
        work_size = tuple(int(round(side * max(upscale, 1.0))) for side in upright.shape[-2:])
        mode = self.config.get("text_straighten", "both")
        upright, info = text.straighten(image, upright, work_size, deskew_text=self.config.get("text_deskew", True),
                                        mode=mode if mode else "none")
        return np.ascontiguousarray(np.rot90(upright, turns, axes=(1, 2))), info

    def correct_color(self, rectified, inside):
        config = self.config
        result = color.correct_illumination(rectified, inside, grid=config.get("illumination_grid", 14),
                                            smoothness=config.get("illumination_smoothness", 0.03))
        if config.get("white_balance", True):
            result = color.white_balance(result, inside)
        if config.get("ink_levels", True):
            result = color.ink_levels(result, inside)
        if config.get("trim_outside"):
            result, inside = color.trim_outside(result, inside, config["trim_outside"])
        return result, inside

    def rectify(self, image, output_size=None, text_straightening=True, color_correction=False, orientation_fix=True):
        with limited_blas(1):
            return self._rectify(load_image(image), output_size, text_straightening, color_correction, orientation_fix)

    def _rectify(self, image, output_size, text_straightening, color_correction, orientation_fix):
        staged = self._model_stage(image, output_size, orientation_fix)
        return self._finish_stage(image, staged, text_straightening, color_correction)

    def _model_stage(self, image, output_size, orientation_fix):
        geometry = self._estimate(image)
        result, inside, flow = self.unwarp(image, geometry, output_size)
        turns, confidence = self.orientation(result) if orientation_fix and self.runner.has("orientation") else (0, 1.0)
        info = dict(geometry.info, orientation=turns, orientation_confidence=round(confidence, 3))
        return result, inside, flow, turns, info

    def rectify_many(self, images, output_size=None, text_straightening=True, color_correction=False, orientation_fix=True):
        if self.runner.low_memory:
            for source in images:
                yield self.rectify(source, output_size, text_straightening, color_correction, orientation_fix)
            return
        handoff = queue.Queue(maxsize=1)
        failure = []

        def produce():
            try:
                with limited_blas(1):
                    for source in images:
                        image = load_image(source)
                        handoff.put((image, self._model_stage(image, output_size, orientation_fix)))
            except BaseException as error:
                failure.append(error)
            finally:
                handoff.put(None)

        worker = threading.Thread(target=produce, daemon=True)
        worker.start()
        with limited_blas(1):
            while True:
                item = handoff.get()
                if item is None:
                    break
                yield self._finish_stage(item[0], item[1], text_straightening, color_correction)
        worker.join()
        if failure:
            raise failure[0]

    def _finish_stage(self, image, staged, text_straightening, color_correction):
        result, inside, flow, turns, info = staged
        if text_straightening:
            flow, text_info = self.straighten_text(image, flow, turns)
            if text_info:
                info["text"] = text_info
                result, inside = unwarp(image, flow)
        if color_correction:
            result, inside = self.correct_color(result, inside)
        if turns:
            result = np.ascontiguousarray(np.rot90(result, -turns))
            inside = np.ascontiguousarray(np.rot90(inside, -turns))
        if self.runner.low_memory:
            self.runner.release()
        return Result(image=to_bytes(result), flow=flow, inside=inside, orientation=turns, info=info)

    __call__ = rectify
