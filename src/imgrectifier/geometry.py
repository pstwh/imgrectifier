from dataclasses import dataclass

import numpy as np

from .imaging import BYTE_TO_UNIT, interpolation_matrix, resize_2d, resize_field, resize_rgb
from .physics import identity_flow, is_clean_flat_scan

FLOW_SIZE = 448
INPUT_SIZE = 448
SIDE = 17
QUAD_INDEX = [0, SIDE - 1, SIDE * (SIDE - 1), SIDE * SIDE - 1]


@dataclass
class Geometry:
    flow: np.ndarray
    aspect: float
    mesh_full: np.ndarray
    crop_box: tuple
    info: dict


_matrix_cache = {}


def cached_matrix(out_size, in_size):
    key = (out_size, in_size)
    if key not in _matrix_cache:
        _matrix_cache[key] = interpolation_matrix(out_size, in_size)
    return _matrix_cache[key]


def mesh_to_flow(mesh, size=FLOW_SIZE):
    grid = mesh.reshape(SIDE, SIDE, 2).transpose(2, 0, 1)
    up = cached_matrix(size, SIDE)
    flow = np.einsum("oh,chw,pw->cop", up, grid, up, optimize=True)
    return np.clip(flow, -1.0, 2.0).astype(np.float32)


def flow_to_mesh(flow):
    down = cached_matrix(SIDE, flow.shape[-1])
    nodes = np.einsum("oh,chw,pw->cop", down, flow, down, optimize=True)
    return nodes.transpose(1, 2, 0).reshape(-1, 2).astype(np.float32)


def flow_corners(flow):
    return [[round(float(flow[0, y, x]), 4), round(float(flow[1, y, x]), 4)] for y, x in ((0, 0), (0, -1), (-1, -1), (-1, 0))]


def fold_fraction(flow):
    coarse = flow[:, ::4, ::4]
    dx = (coarse[:, :, 1:] - coarse[:, :, :-1])[:, :-1, :]
    dy = (coarse[:, 1:, :] - coarse[:, :-1, :])[:, :, :-1]
    det = dx[0] * dy[1] - dx[1] * dy[0]
    return float((det <= 0).mean())


def homography_flow(corners, size=FLOW_SIZE, ridge=1e-6):
    source = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    rows, targets = [], []
    for (x, y), (u, v) in zip(source, corners.astype(np.float64)):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        targets += [u, v]
    try:
        solution = np.linalg.solve(np.array(rows) + ridge * np.eye(8), np.array(targets))
    except np.linalg.LinAlgError:
        return None
    homography = np.append(solution, 1.0).reshape(3, 3)
    grid = np.linspace(0.0, 1.0, size)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    mapped = homography @ np.stack([xx.ravel(), yy.ravel(), np.ones(size * size)])
    denominator = np.where(np.abs(mapped[2]) < 1e-6, 1e-6, mapped[2])
    flow = (mapped[:2] / denominator).reshape(2, size, size)
    if not np.isfinite(flow).all():
        return None
    return np.clip(flow, -1.0, 2.0).astype(np.float32)


def plane_arc_aspect(mesh, width, height, focal_scale):
    focal = focal_scale * max(width, height)
    pixel = mesh * np.array([width, height]) - np.array([width / 2.0, height / 2.0])
    rays = np.concatenate([pixel / focal, np.ones((pixel.shape[0], 1))], axis=1)
    m1, m2, m3, m4 = rays[QUAD_INDEX]
    denominator_2 = np.dot(np.cross(m2, m4), m3)
    denominator_3 = np.dot(np.cross(m3, m4), m2)
    if abs(denominator_2) < 1e-12 or abs(denominator_3) < 1e-12:
        return float("nan")
    k2 = np.dot(np.cross(m1, m4), m3) / denominator_2
    k3 = np.dot(np.cross(m1, m4), m2) / denominator_3
    if k2 <= 0 or k3 <= 0:
        return float("nan")
    p1, p2, p3 = m1, k2 * m2, k3 * m3
    normal = np.cross(p2 - p1, p3 - p1)
    projected = rays @ normal
    depth = np.dot(normal, p1) / np.where(np.abs(projected) < 1e-12, 1e-12, projected)
    if np.any(depth <= 0):
        return float("nan")
    points = (rays * depth[:, None]).reshape(SIDE, SIDE, 3)
    rows = np.linalg.norm(np.diff(points, axis=1), axis=-1).sum(axis=1).mean()
    columns = np.linalg.norm(np.diff(points, axis=0), axis=-1).sum(axis=0).mean()
    return columns / max(rows, 1e-9)


def estimate_aspect_from_flow(flow, width, height, focal_scale=0.8):
    mx = resize_2d(flow[0], SIDE, SIDE, area=True)
    my = resize_2d(flow[1], SIDE, SIDE, area=True)
    m17 = np.stack([mx, my], axis=-1).reshape(-1, 2)
    aspect = plane_arc_aspect(m17, width, height, focal_scale)
    if np.isfinite(aspect) and 0.15 <= aspect <= 6.0:
        return float(aspect)
    return float(height) / max(float(width), 1.0)


class GeometryEstimator:
    def __init__(self, runner, config):
        self.runner = runner
        self.config = config

    def _stage1_input(self, image):
        h, w = image.shape[:2]
        resized = resize_rgb(image, INPUT_SIZE, INPUT_SIZE, area=max(h, w) > INPUT_SIZE)
        return np.ascontiguousarray(BYTE_TO_UNIT[resized].transpose(2, 0, 1)[None], dtype=np.float32)

    def _predict_stage1(self, image, photo=None):
        h, w = image.shape[:2]
        src = photo if photo is not None else image
        m1 = self.runner.run("stage1", self._stage1_input(src))[0][0]
        xs = np.clip(m1[..., 0], 0.0, 1.0)
        ys = np.clip(m1[..., 1], 0.0, 1.0)
        x0, x1, y0, y1 = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
        bw, bh = x1 - x0, y1 - y0
        zoom_max = self.config.get("stage1_zoom_max_span", 0.72)
        zoom_margin = self.config.get("stage1_zoom_margin", 0.10)
        if max(bw, bh) >= zoom_max or bw <= 0.10 or bh <= 0.10:
            return m1, None
        px0 = int(round(max(0.0, x0 - bw * zoom_margin) * (w - 1)))
        py0 = int(round(max(0.0, y0 - bh * zoom_margin) * (h - 1)))
        px1 = int(round(min(1.0, x1 + bw * zoom_margin) * (w - 1)))
        py1 = int(round(min(1.0, y1 + bh * zoom_margin) * (h - 1)))
        if px1 - px0 < 64 or py1 - py0 < 64:
            return m1, None
        crop = image[py0:py1 + 1, px0:px1 + 1]
        m2 = self.runner.run("stage1", self._stage1_input(crop))[0][0]
        out = m2.copy()
        out[..., 0] = (px0 + m2[..., 0] * (px1 - px0)) / max(w - 1, 1)
        out[..., 1] = (py0 + m2[..., 1] * (py1 - py0)) / max(h - 1, 1)
        crop_box = (px0 / max(w - 1, 1), py0 / max(h - 1, 1), (px1 - px0) / max(w - 1, 1), (py1 - py0) / max(h - 1, 1))
        return out, crop_box

    def estimate(self, image, photo=None):
        height, width = image.shape[:2]
        src = photo if photo is not None else image
        if self.config.get("flat_guard", True) and is_clean_flat_scan(src):
            flow = identity_flow(FLOW_SIZE)
            aspect = float(height) / max(float(width), 1.0)
            mesh_full = flow_to_mesh(flow)
            info = {
                "aspect": round(aspect, 3),
                "model": "flat_guard",
                "flat_guard": True,
                "fold_fraction": 0.0,
                "homography": False,
                "corners": flow_corners(flow),
            }
            return Geometry(flow=flow, aspect=aspect, mesh_full=mesh_full, crop_box=None, info=info)

        mesh, crop_box = self._predict_stage1(image, photo=photo)
        flow = resize_flow(np.ascontiguousarray(mesh.transpose(2, 0, 1), dtype=np.float32), FLOW_SIZE, FLOW_SIZE)
        mesh_full = mesh.reshape(-1, 2).astype(np.float32)
        aspect = estimate_aspect_from_flow(flow, width, height, self.config.get("focal_scale", 0.8))
        folds = fold_fraction(flow)
        homography = False
        if folds > self.config.get("max_fold_fraction", 0.02):
            planar = homography_flow(mesh_full[QUAD_INDEX])
            if planar is not None:
                flow, homography = planar, True
        info = {
            "aspect": round(float(aspect), 3),
            "model": "stage1",
            "flat_guard": False,
            "zoomed": crop_box is not None,
            "fold_fraction": round(folds, 4),
            "homography": homography,
            "corners": flow_corners(flow),
        }
        return Geometry(flow=flow, aspect=float(aspect), mesh_full=mesh_full, crop_box=crop_box, info=info)


def output_shape(aspect, output_size):
    if aspect > 1.0:
        return output_size, max(1, int(output_size / aspect))
    return max(1, int(output_size * aspect)), output_size


def resize_flow(flow, out_h, out_w):
    return resize_field(flow, out_h, out_w)
