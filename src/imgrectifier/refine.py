import numpy as np

from .imaging import THREADS, _native, resize_rgb
from .physics import apply_flat_fullframe_guard, fuse_phys_with_glyphs, solve_physics

def _sample_flow_extrapolated(plane, pad, x, y):
    size = plane.shape[0]
    last = float(size - 1)
    fx = x - float(pad)
    fy = y - float(pad)
    cx = np.clip(fx, 0.0, last)
    cy = np.clip(fy, 0.0, last)
    x0 = np.minimum(np.trunc(cx).astype(np.int64), size - 1)
    y0 = np.minimum(np.trunc(cy).astype(np.int64), size - 1)
    x1 = np.where(x0 < size - 1, x0 + 1, x0)
    y1 = np.where(y0 < size - 1, y0 + 1, y0)
    tx = cx - x0
    ty = cy - y0
    wide = plane.astype(np.float64)
    value = (1.0 - ty) * ((1.0 - tx) * wide[y0, x0] + tx * wide[y0, x1]) + ty * ((1.0 - tx) * wide[y1, x0] + tx * wide[y1, x1])
    if size <= 8:
        return value.astype(np.float32)
    left, right = fx < 0.0, fx > last

    def edge(row, near, far):
        return (plane[row, near] - plane[row, far]).astype(np.float64)

    slope_left = ((1.0 - ty) * edge(y0, 0, 8) + ty * edge(y1, 0, 8)) * 0.125
    slope_right = ((1.0 - ty) * edge(y0, size - 1, size - 9) + ty * edge(y1, size - 1, size - 9)) * 0.125
    value = np.where(left, value + slope_left * (-fx), np.where(right, value + slope_right * (fx - last), value))

    def border_row(row):
        line = (1.0 - tx) * wide[row, x0] + tx * wide[row, x1]
        line = np.where(left, line + float(plane[row, 0] - plane[row, 8]) * 0.125 * (-fx), line)
        return np.where(right, line + float(plane[row, size - 1] - plane[row, size - 9]) * 0.125 * (fx - last), line)

    top = (border_row(0) - border_row(8)) * 0.125 * (-fy)
    bottom = (border_row(size - 1) - border_row(size - 9)) * 0.125 * (fy - last)
    value = np.where(fy < 0.0, value + top, np.where(fy > last, value + bottom, value))
    return value.astype(np.float32)


def _sample_photo_const0_numpy(photo, map_x, map_y):
    h, w = photo.shape[:2]
    map_x = np.asarray(map_x, np.float32)
    map_y = np.asarray(map_y, np.float32)
    reachable = (map_x >= -1.0) & (map_y >= -1.0) & (map_x <= np.float32(w)) & (map_y <= np.float32(h))
    safe_x = np.where(reachable, map_x, np.float32(0.0))
    safe_y = np.where(reachable, map_y, np.float32(0.0))
    x0 = np.floor(safe_x).astype(np.int64)
    y0 = np.floor(safe_y).astype(np.int64)
    tx = safe_x - x0.astype(np.float32)
    ty = safe_y - y0.astype(np.float32)
    one = np.float32(1.0)

    def tap(ys, xs):
        valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        values = photo[np.clip(ys, 0, h - 1), np.clip(xs, 0, w - 1)].astype(np.float32)
        return np.where(valid[..., None], values, np.float32(0.0))

    top = (one - tx)[..., None] * tap(y0, x0) + tx[..., None] * tap(y0, x0 + 1)
    bottom = (one - tx)[..., None] * tap(y0 + 1, x0) + tx[..., None] * tap(y0 + 1, x0 + 1)
    sampled = (one - ty)[..., None] * top + ty[..., None] * bottom
    sampled = np.where(reachable[..., None], sampled, np.float32(0.0)) * (np.float32(1.0) / np.float32(255.0))
    return np.ascontiguousarray(np.moveaxis(sampled, -1, 0), np.float32)


class MeshRefiner:
    def __init__(self, runner, config):
        self.runner = runner
        self.config = config
        self.names = sorted(name for name in runner.files() if name.startswith("refiner"))
        self.has_physnet = runner.has("physnet")
        self.view_size = int(config.get("refine_view", 512))
        self.photo_size = int(config.get("refine_photo", 960))
        self.margin = float(config.get("refine_margin", 0.10))
        self.iterations = int(config.get("refine_iterations", 3))
        self.early_stop = float(config.get("refine_early_stop", 0.0022))
        self.phys_view = int(config.get("physnet_view", 448))
        self.phys_photo = int(config.get("physnet_photo", 640))
        self.phys_margin = float(config.get("physnet_margin", 0.12))
        self.glyph_fuse = bool(config.get("physnet_glyph_fuse", True))
        self.glyph_weight = float(config.get("physnet_glyph_weight", 0.85))
        self.solver_config = dict(config.get("physics_solver", {}))

    @property
    def available(self):
        return bool(self.names) or self.has_physnet

    def _view_inputs(self, photo, flow, view_size, margin):
        size = flow.shape[-1]
        pad = int(round(margin * (size - 1)))
        if _native is not None:
            vflow = np.empty((2, view_size, view_size), np.float32)
            rect = np.empty((3, view_size, view_size), np.float32)
            _native.refiner_prep(np.ascontiguousarray(photo, np.uint8), np.ascontiguousarray(flow, np.float32), pad, vflow, rect, THREADS)
            return pad, size + 2 * pad, {"rectified": rect[None], "flow": vflow[None]}
        full = size + 2 * pad
        step = (full - 1) / (view_size - 1) if view_size > 1 else 0.0
        positions = np.arange(view_size, dtype=np.float64) * step
        grid_x, grid_y = positions[None, :], positions[:, None]
        view_flow = np.stack([_sample_flow_extrapolated(plane, pad, grid_x, grid_y) for plane in flow])
        ph, pw = photo.shape[:2]
        rect = _sample_photo_const0_numpy(photo, view_flow[0] * np.float32(pw - 1), view_flow[1] * np.float32(ph - 1))
        return pad, full, {"rectified": rect[None], "flow": np.ascontiguousarray(view_flow[None], np.float32)}

    def step(self, photo, flow):
        pad, full, feed = self._view_inputs(photo, flow, self.view_size, self.margin)
        outputs = self.runner.run_feeds([(name, feed) for name in self.names])
        flow = np.ascontiguousarray(flow, np.float32)
        refined, max_delta = [], 0.0
        for output in outputs:
            residual = np.ascontiguousarray(output[0][0], np.float32)
            max_delta = max(max_delta, float(np.abs(residual).max()))
            refined.append(self._compose(flow, residual, pad, full))
        next_flow = refined[0] if len(refined) == 1 else (sum(refined) / np.float32(len(refined))).astype(np.float32)
        return next_flow, max_delta

    @staticmethod
    def _compose(flow, residual, pad, full):
        if _native is not None:
            composed = np.empty_like(flow)
            _native.refiner_compose(flow, residual, pad, composed, THREADS)
            return composed
        size, cells = flow.shape[-1], residual.shape[-1]
        position = (pad + np.arange(size)).astype(np.float64) * ((cells - 1) / (full - 1))
        lower = np.clip(np.floor(position).astype(np.int64), 0, cells - 1)
        upper = np.clip(lower + 1, 0, cells - 1)
        weight = position - lower
        wy, wx = weight[:, None], weight[None, :]
        r0, r1, c0, c1 = lower[:, None], upper[:, None], lower[None, :], upper[None, :]
        shift_x, shift_y = [(1.0 - wy) * ((1.0 - wx) * plane[r0, c0] + wx * plane[r0, c1])
                            + wy * ((1.0 - wx) * plane[r1, c0] + wx * plane[r1, c1]) for plane in residual.astype(np.float64)]
        index = np.arange(size, dtype=np.float64)
        map_x = np.clip(index[None, :] + shift_x * float(full - 1) + float(pad), 0.0, float(full - 1))
        map_y = np.clip(index[:, None] + shift_y * float(full - 1) + float(pad), 0.0, float(full - 1))
        return np.stack([_sample_flow_extrapolated(plane, pad, map_x, map_y) for plane in flow])

    def predict_physics(self, photo, flow):
        _, _, feed = self._view_inputs(photo, flow, self.phys_view, self.phys_margin)
        ori, oriv, ocf, ls, cr, pap, occ = self.runner.run_feed("physnet", feed)
        return {
            "orient": ori[0].transpose(1, 2, 0),
            "orient_v": oriv[0].transpose(1, 2, 0),
            "orient_conf": ocf[0, 0],
            "log_stretch": ls[0].transpose(1, 2, 0),
            "crease": cr[0, 0],
            "paper_prob": pap[0, 0],
            "occ_prob": occ[0, 0],
        }

    def refine_neural(self, image, flow, iterations=None, photo=None):
        if photo is not None and photo.shape[:2] == (self.photo_size, self.photo_size):
            photo_ref = photo
        else:
            h, w = image.shape[:2]
            photo_ref = resize_rgb(image, self.photo_size, self.photo_size, area=max(h, w) > self.photo_size)
        flow = np.ascontiguousarray(flow, dtype=np.float32)
        iters = self.iterations if iterations is None else iterations
        if self.names:
            for idx in range(iters):
                flow, max_delta = self.step(photo_ref, flow)
                if iterations is None and idx >= 1 and self.early_stop > 0.0 and max_delta < self.early_stop:
                    break
        phys_dict = None
        if self.has_physnet and self.config.get("physics_refine", True):
            if self.phys_photo == self.photo_size:
                photo_phys = photo_ref
            else:
                photo_phys = resize_rgb(photo_ref, self.phys_photo, self.phys_photo, area=self.photo_size > self.phys_photo)
            phys_dict = self.predict_physics(photo_phys, flow)
        return flow, phys_dict

    def solve_from_phys(self, image, flow, phys_dict):
        if phys_dict is None:
            return flow, False
        if self.glyph_fuse:
            phys_dict = fuse_phys_with_glyphs(image, flow, phys_dict, margin=self.phys_margin, glyph_weight=self.glyph_weight)
        flow = solve_physics(flow, phys_dict, margin=self.phys_margin, **self.solver_config)
        guarded = False
        if self.config.get("flat_guard", True):
            flow, guarded = apply_flat_fullframe_guard(flow, phys_dict, margin=self.phys_margin)
        return flow, guarded

    def refine_full(self, image, flow, iterations=None):
        flow, phys_dict = self.refine_neural(image, flow, iterations=iterations)
        return self.solve_from_phys(image, flow, phys_dict)

    def refine(self, image, flow, iterations=None):
        flow, _ = self.refine_full(image, flow, iterations=iterations)
        return flow
