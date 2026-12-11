import queue
import threading
from dataclasses import dataclass, field

import numpy as np

from . import color, orientation, text
from ._threads import limited_blas
from .geometry import GeometryEstimator, estimate_aspect_from_flow, flow_corners, output_shape, resize_flow
from .imaging import load_image, resize_rgb, save_image, to_bytes, unwarp, unwarp_u8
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
        return save_image(self.image, path, quality=quality)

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

    def _shared_photo(self, image):
        size = int(self.config.get("refine_photo", 960))
        h, w = image.shape[:2]
        return resize_rgb(image, size, size, area=max(h, w) > size)

    def _estimate(self, image):
        photo = self._shared_photo(image)
        geometry = self.geometry_estimator.estimate(image, photo=photo)
        if not geometry.info.get("flat_guard") and self.mesh_refiner is not None:
            flow, phys_dict = self.mesh_refiner.refine_neural(image, geometry.flow, photo=photo)
            flow, guarded = self.mesh_refiner.solve_from_phys(image, flow, phys_dict)
            geometry = self._apply_refined_flow(image, geometry, flow, guarded)
        return geometry

    def refine_geometry(self, image, geometry, iterations=None):
        image = load_image(image)
        if geometry.info.get("flat_guard"):
            return geometry
        refiner = self.mesh_refiner or MeshRefiner(self.runner, self.config)
        flow, guarded = refiner.refine_full(image, geometry.flow, iterations)
        return self._apply_refined_flow(image, geometry, flow, guarded)

    def _apply_refined_flow(self, image, geometry, flow, guarded):
        height, width = image.shape[:2]
        if guarded:
            aspect = float(height) / max(float(width), 1.0)
        else:
            aspect = estimate_aspect_from_flow(flow, width, height, self.config.get("focal_scale", 0.8))
        geometry.flow = flow
        geometry.aspect = aspect
        geometry.info = dict(
            geometry.info,
            aspect=round(float(aspect), 3),
            refined=True,
            flat_guard=guarded,
            corners=flow_corners(flow),
        )
        return geometry

    def unwarp(self, image, geometry, output_size=None):
        image = load_image(image)
        out_h, out_w = output_shape(geometry.aspect, output_size or self.config.get("output_size", 1280))
        if geometry.info.get("flat_guard"):
            h, w = image.shape[:2]
            resized = resize_rgb(image, out_h, out_w, area=max(h, w) > max(out_h, out_w))
            return resized.astype(np.float32) / np.float32(255.0), np.ones((out_h, out_w), dtype=bool), resize_flow(geometry.flow, out_h, out_w)
        result, inside = unwarp(image, geometry.flow, out_h, out_w)
        return result, inside, resize_flow(geometry.flow, out_h, out_w)

    def orientation(self, rectified):
        return orientation.predict(
            self.runner,
            rectified,
            self.config.get("orientation_confidence", 0.0),
            self.config.get("orientation_flip_confidence"),
            self.config.get("orientation_fast_confidence", 0.985),
        )

    def straighten_text(self, image, flow, turns=0, aspect=None):
        image = load_image(image)
        upright = np.ascontiguousarray(np.rot90(flow, -turns, axes=(1, 2)))
        target_dim = int(self.config.get("text_straighten_size", 640))
        if aspect is not None:
            upright_aspect = (1.0 / max(aspect, 1e-3)) if turns % 2 == 1 else aspect
            work_size = output_shape(upright_aspect, target_dim)
        else:
            uh, uw = upright.shape[-2:]
            scale = min(1.0, target_dim / max(uh, uw, 1))
            work_size = (max(1, int(round(uh * scale))), max(1, int(round(uw * scale))))
        mode = self.config.get("text_straighten", "both")
        upright, info = text.straighten(
            image,
            upright,
            work_size,
            deskew_text=self.config.get("text_deskew", True),
            mode=mode if mode else "none",
        )
        return np.ascontiguousarray(np.rot90(upright, turns, axes=(1, 2))), info

    def correct_color(self, rectified, inside):
        config = self.config
        result = color.correct_illumination(
            rectified,
            inside,
            grid=config.get("illumination_grid", 14),
            smoothness=config.get("illumination_smoothness", 0.03),
        )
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

    def _orientation_preview(self, image, geometry):
        preview_dim = int(self.config.get("orientation_preview_size", 640))
        if geometry.info.get("flat_guard"):
            h, w = image.shape[:2]
            if max(h, w) <= preview_dim:
                return image
            scale = preview_dim / max(h, w)
            return resize_rgb(image, max(1, int(round(h * scale))), max(1, int(round(w * scale))), area=True)
        prev_h, prev_w = output_shape(geometry.aspect, preview_dim)
        preview, _ = unwarp_u8(image, geometry.flow, prev_h, prev_w, fill=255)
        return preview

    def _model_stage(self, image, output_size, orientation_fix):
        photo = self._shared_photo(image)
        geometry = self.geometry_estimator.estimate(image, photo=photo)
        phys_dict = None
        if not geometry.info.get("flat_guard") and self.mesh_refiner is not None:
            flow, phys_dict = self.mesh_refiner.refine_neural(image, geometry.flow, photo=photo)
            geometry.flow = flow
            height, width = image.shape[:2]
            geometry.aspect = estimate_aspect_from_flow(flow, width, height, self.config.get("focal_scale", 0.8))
        if orientation_fix and self.runner.has("orientation"):
            preview = self._orientation_preview(image, geometry)
            turns, confidence = self.orientation(preview)
        else:
            turns, confidence = 0, 1.0
        return geometry, phys_dict, turns, confidence, output_size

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
        geometry, phys_dict, turns, confidence, output_size = staged
        if not geometry.info.get("flat_guard") and self.mesh_refiner is not None:
            flow, guarded = self.mesh_refiner.solve_from_phys(image, geometry.flow, phys_dict)
            geometry = self._apply_refined_flow(image, geometry, flow, guarded)
        info = dict(geometry.info, orientation=turns, orientation_confidence=round(confidence, 3))
        out_h, out_w = output_shape(geometry.aspect, output_size or self.config.get("output_size", 1280))
        if info.get("flat_guard"):
            h, w = image.shape[:2]
            image_u8 = resize_rgb(image, out_h, out_w, area=max(h, w) > max(out_h, out_w))
            inside = np.ones((out_h, out_w), dtype=bool)
            flow = resize_flow(geometry.flow, out_h, out_w)
            if color_correction:
                result, inside = self.correct_color(image_u8.astype(np.float32) / np.float32(255.0), inside)
                image_u8 = to_bytes(result)
        else:
            flow = geometry.flow
            if text_straightening:
                flow, text_info = self.straighten_text(image, flow, turns, aspect=geometry.aspect)
                if text_info:
                    info["text"] = text_info
            if color_correction:
                result, inside = unwarp(image, flow, out_h, out_w)
                result, inside = self.correct_color(result, inside)
                image_u8 = to_bytes(result)
            else:
                image_u8, inside = unwarp_u8(image, flow, out_h, out_w, fill=255)
            flow = resize_flow(flow, out_h, out_w)
        if turns:
            image_u8 = np.ascontiguousarray(np.rot90(image_u8, -turns))
            inside = np.ascontiguousarray(np.rot90(inside, -turns))
        if self.runner.low_memory:
            self.runner.release()
        return Result(image=image_u8, flow=flow, inside=inside, orientation=turns, info=info)

    __call__ = rectify
