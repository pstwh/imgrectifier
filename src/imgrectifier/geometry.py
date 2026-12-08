import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .imaging import _native, interpolation_matrix, model_input, resize_field

FLOW_SIZE = 448
INPUT_SIZE = 448
SIDE = 17
QUAD_INDEX = [0, SIDE - 1, SIDE * (SIDE - 1), SIDE * SIDE - 1]


@dataclass
class Pass:
    flow: np.ndarray
    aspect: float
    mesh: np.ndarray
    crop_box: tuple = None
    extras: dict = field(default_factory=dict)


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


def unrotate_coords(flow, times):
    x, y = flow[0], flow[1]
    for _ in range(times % 4):
        x, y = 1.0 - y, x
    return np.stack([x, y]).astype(np.float32)


def align_rotation(flow, reference):
    if _native is not None and flow.shape[1] == flow.shape[2]:
        errors = _native.rotation_errors(np.ascontiguousarray(flow, dtype=np.float32), np.ascontiguousarray(reference, dtype=np.float32))
        return np.ascontiguousarray(np.rot90(flow, int(np.argmin(errors)), axes=(1, 2)))
    candidates = [np.rot90(flow, k, axes=(1, 2)) for k in range(4)]
    errors = [float(np.abs(candidate - reference).mean()) for candidate in candidates]
    return np.ascontiguousarray(candidates[int(np.argmin(errors))])


def tta_flow(meshes):
    flows = [unrotate_coords(mesh_to_flow(mesh), j) for j, mesh in enumerate(meshes)]
    aligned = [flows[0]] + [align_rotation(flow, flows[0]) for flow in flows[1:]]
    if len(aligned) == 4:
        a, b, c, d = aligned
        low_ab, high_ab = np.minimum(a, b), np.maximum(a, b)
        low_cd, high_cd = np.minimum(c, d), np.maximum(c, d)
        return np.minimum(np.maximum(low_ab, low_cd), np.minimum(high_ab, high_cd))
    return np.sort(np.stack(aligned), axis=0)[(len(aligned) - 1) // 2]


def canonical_k(corners):
    best_k, best_score = 0, -9e9
    current = corners
    for k in range(4):
        score = float(current[1][0] - current[0][0])
        if score > best_score:
            best_score, best_k = score, k
        current = current[[1, 3, 0, 2]]
    return best_k


def rotated_inputs(image_input):
    return np.stack([np.rot90(image_input, j, axes=(1, 2)) for j in range(4)])


def pass_from_outputs(aspects, meshes, tta):
    if tta:
        flow = tta_flow(meshes)
        mesh = flow_to_mesh(flow)
    else:
        mesh = meshes[0]
        flow = mesh_to_flow(mesh)
    aspect = float(aspects[0])
    if canonical_k(mesh[QUAD_INDEX]) % 2 == 1:
        aspect = 1.0 / max(aspect, 1e-3)
    return Pass(flow=flow, aspect=aspect, mesh=mesh)


def context_box(mesh, margin):
    x0, y0 = float(mesh[:, 0].min()), float(mesh[:, 1].min())
    x1, y1 = float(mesh[:, 0].max()), float(mesh[:, 1].max())
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    return x0 - mx, y0 - my, x1 + mx, y1 + my


def shrink_box(box, side, amount):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if side == "top":
        return x0, y0 + amount * h, x1, y1
    if side == "bottom":
        return x0, y0, x1, y1 - amount * h
    if side == "left":
        return x0 + amount * w, y0, x1, y1
    return x0, y0, x1 - amount * w, y1


def mesh_gap(flow, side):
    if side == "top":
        return float(flow[1, 0, :].min())
    if side == "bottom":
        return float(1.0 - flow[1, -1, :].max())
    if side == "left":
        return float(flow[0, :, 0].min())
    return float(1.0 - flow[0, :, -1].max())


def to_full_frame(flow, crop_box):
    if crop_box is None:
        return flow
    bx0, by0, bw, bh = crop_box
    return np.stack([bx0 + flow[0] * bw, by0 + flow[1] * bh]).astype(np.float32)


def outline(flow, width, height):
    field_hw = flow.transpose(1, 2, 0)
    points = np.concatenate([field_hw[0, :], field_hw[:, -1], field_hw[-1, ::-1], field_hw[::-1, 0]])
    return (points * np.array([width - 1, height - 1])).astype(np.float32)


def covered_area(flow, width, height):
    return float(abs(cv2.contourArea(outline(flow, width, height))))


def polygon_mask(flow, width, height):
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [outline(flow, width, height).astype(np.int32)], 1)
    return mask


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


def byte_median(values):
    medians = []
    for channel in range(values.shape[1]):
        counts = np.cumsum(np.bincount(values[:, channel], minlength=256))
        total = int(counts[-1])
        lower = int(np.searchsorted(counts, (total - 1) // 2, side="right"))
        upper = int(np.searchsorted(counts, total // 2, side="right"))
        medians.append(np.float32(lower) if lower == upper else (np.float32(lower) + np.float32(upper)) / np.float32(2))
    return np.array(medians, dtype=np.float32)


def lab_median(image, mask):
    pixels = np.compress(mask.ravel(), image.reshape(-1, 3), axis=0)
    if len(pixels) == 0:
        return None
    return byte_median(cv2.cvtColor(pixels[None], cv2.COLOR_RGB2LAB)[0])


class GeometryEstimator:
    def __init__(self, runner, config):
        self.runner = runner
        self.config = config

    def predict(self, jobs):
        results = []
        for name, inputs in jobs:
            aspects, meshes = self.runner.mesh(name, inputs)
            results.append((aspects, meshes))
        return results

    def first_pass(self, image, tta=True):
        inputs = model_input(image)
        name = "localizer" if self.runner.has("localizer") else "rectifier"
        aspects, meshes = self.runner.mesh(name, rotated_inputs(inputs) if tta else inputs[None])
        return pass_from_outputs(aspects, meshes, tta)

    def background_color(self, image, flow):
        height, width = image.shape[:2]
        mask = cv2.dilate(polygon_mask(flow, width, height), np.ones((15, 15), np.uint8))
        if int((mask == 0).sum()) < 200:
            return None
        return lab_median(image, mask == 0)

    def band_is_background(self, image, background, box, trial):
        if background is None:
            return False
        height, width = image.shape[:2]
        x0, y0 = int(max(0, min(box[0], trial[0])) * (width - 1)), int(max(0, min(box[1], trial[1])) * (height - 1))
        x1, y1 = int(min(1, max(box[2], trial[2])) * (width - 1)), int(min(1, max(box[3], trial[3])) * (height - 1))
        if trial[1] > box[1]:
            region = image[int(max(0, box[1]) * (height - 1)):int(trial[1] * (height - 1)), x0:x1]
        elif trial[3] < box[3]:
            region = image[int(trial[3] * (height - 1)):int(min(1, box[3]) * (height - 1)), x0:x1]
        elif trial[0] > box[0]:
            region = image[y0:y1, int(max(0, box[0]) * (width - 1)):int(trial[0] * (width - 1))]
        else:
            region = image[y0:y1, int(trial[2] * (width - 1)):int(min(1, box[2]) * (width - 1))]
        if region.size < 300:
            return False
        lab = cv2.cvtColor(np.ascontiguousarray(region), cv2.COLOR_RGB2LAB).reshape(-1, 3)
        return float(np.linalg.norm(byte_median(lab) - background)) <= self.config.get("box_fit_color", 15.0)

    def fit_box(self, image, box, required_gap, flow, amounts=(0.3, 0.15)):
        height, width = image.shape[:2]
        background = self.background_color(image, flow)
        if background is None:
            return box
        cuts = {}
        pending = ["top", "bottom", "left", "right"]
        for amount in amounts:
            candidates = []
            for side in pending:
                trial = shrink_box(box, side, amount)
                px = [int(round(trial[0] * (width - 1))), int(round(trial[1] * (height - 1))),
                      int(round(trial[2] * (width - 1))), int(round(trial[3] * (height - 1)))]
                if px[2] - px[0] < 32 or px[3] - px[1] < 32:
                    continue
                if self.band_is_background(image, background, box, trial):
                    candidates.append((side, px))
            if not candidates:
                continue
            _, meshes = self.runner.mesh("rectifier", np.stack([model_input(image, px) for _, px in candidates]))
            for (side, _), mesh in zip(candidates, meshes):
                if mesh_gap(mesh_to_flow(mesh), side) >= required_gap:
                    cuts[side] = amount
            pending = [side for side in pending if side not in cuts]
        for side in ("top", "bottom", "left", "right"):
            if side in cuts:
                box = shrink_box(box, side, cuts[side])
        return box

    def crop(self, image, first):
        config = self.config
        height, width = image.shape[:2]
        x0, y0, x1, y1 = context_box(first.mesh, config.get("crop_margin", 0.08))
        if config.get("box_fit", True):
            x0, y0, x1, y1 = self.fit_box(image, (x0, y0, x1, y1), config.get("box_fit_margin", 0.12), first.flow)
        px0, py0 = int(round(x0 * (width - 1))), int(round(y0 * (height - 1)))
        px1, py1 = int(round(x1 * (width - 1))), int(round(y1 * (height - 1)))
        square_from = config.get("crop_square_min_aspect")
        elongated = False
        max_aspect = None
        if square_from:
            box_w, box_h = px1 - px0, py1 - py0
            if max(box_w, box_h) >= square_from * max(min(box_w, box_h), 1):
                max_aspect, elongated = 1.0, True
        if max_aspect:
            box_w, box_h = px1 - px0, py1 - py0
            cx, cy = (px0 + px1) / 2.0, (py0 + py1) / 2.0
            if box_w > max_aspect * box_h:
                box_h = box_w / max_aspect
            elif box_h > max_aspect * box_w:
                box_w = box_h / max_aspect
            px0, px1 = int(round(cx - box_w / 2.0)), int(round(cx + box_w / 2.0))
            py0, py1 = int(round(cy - box_h / 2.0)), int(round(cy + box_h / 2.0))
        return (px0, py0, px1, py1), elongated

    def second_pass(self, image, box, model, elongated, tta=True):
        config = self.config
        height, width = image.shape[:2]
        px0, py0, px1, py1 = box
        region_input = model_input(image, box)
        main_model = model
        if elongated and model == "rectifier" and self.runner.has("elongated"):
            main_model = "elongated"
        jobs = [(main_model, region_input)]
        scaled_boxes = []
        if main_model == "elongated":
            cx, cy = (px0 + px1) / 2.0, (py0 + py1) / 2.0
            for scale in config.get("elongated_scales") or []:
                sw, sh = (px1 - px0) * scale, (py1 - py0) * scale
                scaled = (int(round(cx - sw / 2.0)), int(round(cy - sh / 2.0)), int(round(cx + sw / 2.0)), int(round(cy + sh / 2.0)))
                scaled_boxes.append(scaled)
                jobs.append((main_model, model_input(image, scaled)))
        members = []
        if model == "rectifier" and main_model == "rectifier":
            members = [name for name in self.runner.files() if name.startswith("member")]
            jobs += [(member, region_input) for member in members]
        batches = [(name, rotated_inputs(inputs) if tta else inputs[None]) for name, inputs in jobs]
        prefetch = model == "rectifier" and self.fallback_prefetch(box, tta)
        if prefetch:
            batches.append(("fallback", rotated_inputs(region_input)[0::2]))
        outputs = self.runner.mesh_many(batches)
        passes = [pass_from_outputs(aspects, meshes, tta) for aspects, meshes in outputs[:len(jobs)]]
        prefetched = outputs[-1] if prefetch else None
        main = passes[0]
        flow = main.flow
        if scaled_boxes:
            flows = [flow]
            for (qx0, qy0, qx1, qy1), scaled_pass in zip(scaled_boxes, passes[1:1 + len(scaled_boxes)]):
                mapped = np.stack([(qx0 + scaled_pass.flow[0] * (qx1 - qx0) - px0) / max(px1 - px0, 1),
                                   (qy0 + scaled_pass.flow[1] * (qy1 - qy0) - py0) / max(py1 - py0, 1)]).astype(np.float32)
                flows.append(align_rotation(mapped, flow))
            flow = np.mean(np.stack(flows), axis=0)
        if members:
            flows = [flow] + [align_rotation(member_pass.flow, flow) for member_pass in passes[1 + len(scaled_boxes):]]
            weight = config.get("stage_a_ensemble_weight", 1.0 / len(flows))
            weights = [1.0 - weight * (len(flows) - 1)] + [weight] * (len(flows) - 1)
            flow = sum(np.float32(w) * f for w, f in zip(weights, flows))
        crop_box = (px0 / (width - 1), py0 / (height - 1), (px1 - px0) / (width - 1), (py1 - py0) / (height - 1))
        return Pass(flow=to_full_frame(flow.astype(np.float32), crop_box), aspect=main.aspect, mesh=main.mesh, crop_box=crop_box,
                    extras={"model": main_model, "region_input": region_input, "fallback_half": prefetched})

    def fallback_prefetch(self, box, tta):
        return (self.runner.has("fallback") and self.config.get("fallback_gate_margin") is not None and tta
                and self.config.get("tta", True) and box[2] - box[0] >= 32 and box[3] - box[1] >= 32)

    def model_pass(self, image, first, box, elongated, model):
        if box[2] - box[0] >= 32 and box[3] - box[1] >= 32:
            return self.second_pass(image, box, model, elongated, tta=self.config.get("tta", True))
        full_input = model_input(image)
        aspects, meshes = self.runner.mesh(model, rotated_inputs(full_input))
        result = pass_from_outputs(aspects, meshes, True)
        result.extras["region_input"] = full_input
        return result

    def fallback_pass(self, image, first, box, primary_area, prefetched=None):
        config = self.config
        margin = config.get("fallback_gate_margin")
        if margin is None or not config.get("tta", True) or box[2] - box[0] < 32 or box[3] - box[1] < 32:
            return self.model_pass(image, first, box, False, "fallback"), None
        height, width = image.shape[:2]
        px0, py0, px1, py1 = box
        crop_box = (px0 / (width - 1), py0 / (height - 1), (px1 - px0) / (width - 1), (py1 - py0) / (height - 1))
        region_input = model_input(image, box)
        rotated = rotated_inputs(region_input)
        half_aspects, half_meshes = prefetched if prefetched is not None else self.runner.mesh("fallback", rotated[0::2])
        upright = unrotate_coords(mesh_to_flow(half_meshes[0]), 0)
        flipped = align_rotation(unrotate_coords(mesh_to_flow(half_meshes[1]), 2), upright)
        largest = max(covered_area(to_full_frame(flow, crop_box), width, height) for flow in (upright, flipped))
        estimate = primary_area / max(largest, 1.0)
        if estimate >= config.get("fallback_ratio", 0.92) * math.exp(margin):
            return None, estimate
        other_aspects, other_meshes = self.runner.mesh("fallback", rotated[1::2])
        aspects = np.concatenate([half_aspects, other_aspects])[[0, 2, 1, 3]]
        meshes = np.concatenate([half_meshes, other_meshes])[[0, 2, 1, 3]]
        main = pass_from_outputs(aspects, meshes, True)
        return Pass(flow=to_full_frame(main.flow.astype(np.float32), crop_box), aspect=main.aspect, mesh=main.mesh,
                    crop_box=crop_box, extras={"model": "fallback", "region_input": region_input}), None

    def extra_region_is_paper(self, image, primary, backup):
        threshold = self.config.get("fallback_color_check")
        if threshold is None:
            return True
        height, width = image.shape[:2]
        primary_mask = polygon_mask(primary, width, height)
        backup_mask = polygon_mask(backup, width, height).astype(bool)
        extra = backup_mask & ~cv2.dilate(primary_mask, np.ones((9, 9), np.uint8)).astype(bool)
        outside = ~cv2.dilate(backup_mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        if extra.sum() < 300 or outside.sum() < 300:
            return True
        return float(np.linalg.norm(lab_median(image, extra) - lab_median(image, outside))) > threshold

    def global_aspect(self, chosen):
        region_input = chosen.extras.get("region_input")
        if region_input is None or not self.runner.has("global"):
            return None
        aspect, _ = self.runner.run("global", region_input[None])
        return float(aspect[0])

    def estimate(self, image):
        config = self.config
        height, width = image.shape[:2]
        first = self.first_pass(image, tta=config.get("tta", True))
        box, elongated = self.crop(image, first)
        primary = self.model_pass(image, first, box, elongated, "rectifier")
        chosen = primary
        gate_ratio = 1.0
        used = "rectifier"
        if self.runner.has("fallback"):
            primary_area = covered_area(primary.flow, width, height)
            backup, estimate = self.fallback_pass(image, first, box, primary_area, primary.extras.get("fallback_half"))
            gate_ratio = estimate if backup is None else primary_area / max(covered_area(backup.flow, width, height), 1.0)
            if backup is not None and gate_ratio < config.get("fallback_ratio", 0.92) and self.extra_region_is_paper(image, primary.flow, backup.flow):
                chosen, used = backup, "fallback"
                if self.runner.has("fallback_middle"):
                    middle = self.model_pass(image, first, box, False, "fallback_middle")
                    middle_ratio = covered_area(middle.flow, width, height) / max(covered_area(backup.flow, width, height), 1.0)
                    if middle_ratio >= config.get("fallback_ratio", 0.92):
                        chosen, used = middle, "fallback_middle"
        mesh = chosen.mesh
        quad = mesh[QUAD_INDEX]
        aspect = chosen.aspect
        if canonical_k(quad) % 2 == 1:
            aspect = 1.0 / max(aspect, 1e-3)
        mesh_full = mesh * np.array(chosen.crop_box[2:]) + np.array(chosen.crop_box[:2]) if chosen.crop_box else mesh
        geometric = plane_arc_aspect(mesh_full, width, height, config.get("focal_scale", 0.8))
        if np.isfinite(geometric):
            aspect = geometric
        else:
            fallback_aspect = self.global_aspect(chosen)
            if fallback_aspect is not None:
                aspect = fallback_aspect
        flow = chosen.flow
        folds = fold_fraction(flow)
        homography = False
        if folds > config.get("max_fold_fraction", 0.02):
            planar = homography_flow(quad)
            if planar is not None:
                flow, homography = to_full_frame(planar, chosen.crop_box), True
        info = {"aspect": round(float(aspect), 3), "model": used, "gate_ratio": round(float(gate_ratio), 3),
                "fold_fraction": round(folds, 4), "homography": homography, "elongated": elongated,
                "corners": [[round(float(flow[0, y, x]), 4), round(float(flow[1, y, x]), 4)] for y, x in ((0, 0), (0, -1), (-1, -1), (-1, 0))]}
        return Geometry(flow=flow, aspect=float(aspect), mesh_full=mesh_full, crop_box=chosen.crop_box, info=info)


def output_shape(aspect, output_size):
    if aspect > 1.0:
        return output_size, max(1, int(output_size / aspect))
    return max(1, int(output_size * aspect)), output_size


def resize_flow(flow, out_h, out_w):
    return resize_field(flow, out_h, out_w)
