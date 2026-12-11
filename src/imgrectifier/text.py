import math

import numpy as np

from .blur import gaussian, gaussian_many, sobel_xy
from .glyphs import binarize, glyphs, text_lines
from .imaging import THREADS, _native, quantiles, remap_2d, resize_field, warp

MIN_LINES = 6
MAX_ROTATION_DEG = 4.0
MAX_SHIFT_SCALES = 1.5
AGREEMENT_DEG = 1.5
MAX_SLOPE = np.tan(np.radians(10.0))
MIN_COHERENCE = 0.35
VERTICAL_LEVEL = np.float32(-math.tan(float(np.float32(math.pi)) * 0.5))
VERTICAL_SMOOTHING = 1.0
MIN_TEXT_WEIGHT = 0.12
DESKEW_MIN_WEIGHT = 0.08
DESKEW_AGREEMENT = 0.6
DESKEW_MAX_DEG = 5.0


def rectified_gray(image, flow, size):
    return warp(image, flow, size[0], size[1], gray=True)[0]


def sample_flow(flow, source_x, source_y):
    map_x = np.ascontiguousarray(source_x, dtype=np.float32)
    map_y = np.ascontiguousarray(source_y, dtype=np.float32)
    return np.stack([remap_2d(channel, map_x, map_y) for channel in flow]).astype(np.float32)


def line_samples(gray, binary=None, boxes=None):
    if binary is None:
        binary = binarize(gray)
    if boxes is None:
        boxes = glyphs(binary)
    samples = []
    for members in text_lines(binary, boxes):
        xs = members[:, 4]
        ys = members[:, 1] + members[:, 3]
        scale = float(np.median(members[:, 3]))
        slope, intercept = np.polyfit(xs, ys, 1)
        residual = ys - (slope * xs + intercept)
        keep = np.abs(residual) < 0.6 * scale
        if keep.sum() < 5:
            continue
        samples.append((xs[keep], ys[keep], scale, float(np.degrees(np.arctan(slope))), float(keep.sum())))
    return samples


def weighted_median(values, weights):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order]) / weights.sum()
    return float(values[order][np.searchsorted(cumulative, 0.5)])


def glyph_correction(gray, binary=None, boxes=None):
    samples = line_samples(gray, binary, boxes)
    if len(samples) < MIN_LINES:
        return None
    angles = np.array([s[3] for s in samples])
    weights = np.array([s[4] for s in samples])
    rotation = weighted_median(angles, weights)
    agreeing = np.abs(angles - rotation) < AGREEMENT_DEG
    if weights[agreeing].sum() < 0.6 * weights.sum() or abs(rotation) > MAX_ROTATION_DEG:
        return None
    height, width = gray.shape
    shift = np.zeros((height, width), np.float32)
    mass = np.zeros((height, width), np.float32)
    scales = []
    for (xs, ys, scale, _, _), agree in zip(samples, agreeing):
        if not agree:
            continue
        target = np.median(ys)
        offsets = np.clip(ys - target, -MAX_SHIFT_SCALES * scale, MAX_SHIFT_SCALES * scale)
        columns = np.clip(np.round(xs).astype(int), 0, width - 1)
        rows = np.clip(np.round(ys).astype(int), 0, height - 1)
        np.add.at(shift, (rows, columns), offsets)
        np.add.at(mass, (rows, columns), 1.0)
        scales.append(scale)
    sigma = 3.0 * float(np.median(scales))
    blurred_shift, blurred_mass = gaussian_many([shift, mass], sigma)
    peak = 1.0 / (2.0 * np.pi * sigma * sigma)
    confidence = np.clip(blurred_mass / max(peak * 2.0, 1e-9), 0.0, 1.0)
    return blurred_shift / np.maximum(blurred_mass, 1e-6) * confidence


def shift_flow(flow, field):
    height, width = field.shape
    flow_h, flow_w = flow.shape[-2:]
    ys = np.arange(height, dtype=np.float32)[:, None] + field
    xs = np.broadcast_to(np.arange(width, dtype=np.float32)[None, :], (height, width))
    grid = np.stack([xs / np.float32(width - 1) * 2 - 1, ys / np.float32(height - 1) * 2 - 1])
    grid = resize_field(grid, flow_h, flow_w)
    return sample_flow(flow, (grid[0] + 1) / 2 * (flow_w - 1), (grid[1] + 1) / 2 * (flow_h - 1))


def ink_density(gray):
    background = gaussian(gray.astype(np.float32), max(gray.shape) / 60.0)
    ink = np.clip(1.0 - gray.astype(np.float32) / np.maximum(background, 1.0), 0.0, 1.0)
    return ink / max(float(quantiles(ink, [0.995])[0]), 1e-3)


def glyph_height(gray, boxes=None):
    if boxes is None:
        boxes = glyphs(binarize(gray))
    return float(np.median(boxes[:, 3])) if len(boxes) >= 30 else None


def line_spacing(ink, gray, boxes=None):
    letter = glyph_height(gray, boxes)
    if letter is None:
        return None
    height, width = ink.shape
    strips = 8
    spectra = []
    for index in range(strips):
        strip = ink[:, index * width // strips:(index + 1) * width // strips]
        if strip.mean() < 0.02:
            continue
        profile = strip.mean(axis=1) - strip.mean()
        spectra.append(np.abs(np.fft.rfft(profile * np.hanning(len(profile)))))
    if not spectra:
        return None
    spectrum = np.mean(spectra, axis=0)
    frequencies = np.fft.rfftfreq(height)
    valid = (frequencies > 1.0 / (3.5 * letter)) & (frequencies < 1.0 / (1.2 * letter))
    if not valid.any():
        return 1.8 * letter
    return 1.0 / frequencies[valid][int(np.argmax(spectrum[valid]))]


def slope_field(gray, boxes=None):
    ink = ink_density(gray)
    spacing = line_spacing(ink, gray, boxes)
    if spacing is None:
        return None
    smooth = gaussian(ink, max(1.0, 0.35 * spacing))
    gx, gy = sobel_xy(smooth)
    jxx, jyy, jxy, density = gaussian_many([gx * gx, gy * gy, gx * gy, ink], 2.5 * spacing)
    if _native is not None:
        slope, weight = np.empty_like(jxx), np.empty_like(jxx)
        _native.structure_slope(jxx, jyy, jxy, density, slope, weight, MIN_COHERENCE, float(MAX_SLOPE), 0.05, THREADS)
        return slope, weight, spacing
    slope, weight = structure_slope_numpy(jxx, jyy, jxy, density, MIN_COHERENCE, MAX_SLOPE, 0.05)
    return slope, weight, spacing


def structure_slope_numpy(jxx, jyy, jxy, density, min_coherence, max_slope, min_density):
    jxx, jyy, jxy, density = (np.asarray(array, np.float32) for array in (jxx, jyy, jxy, density))
    trace = jxx + jyy
    difference = jyy - jxx
    denominator = trace * trace
    denominator = np.where(denominator < np.float32(1e-12), np.float32(1e-12), denominator)
    twice = np.float32(2.0) * jxy
    coherence = (difference * difference + np.float32(4.0) * jxy * jxy) / denominator
    wide_difference, wide_twice = difference.astype(np.float64), twice.astype(np.float64)
    radius = np.sqrt(wide_difference * wide_difference + wide_twice * wide_twice)
    with np.errstate(divide="ignore", invalid="ignore"):
        positive = (-wide_twice / (wide_difference + radius)).astype(np.float32)
        tilted = ((wide_difference - radius) / wide_twice).astype(np.float32)
    straight = (difference == 0) & ~np.signbit(difference)
    level = np.where(straight, np.copysign(np.float32(0.0), -twice), np.copysign(VERTICAL_LEVEL, twice))
    level = np.where(np.isnan(difference), np.float32(np.nan), level)
    slope = np.where(difference > 0, positive, np.where(twice != 0, tilted, level)).astype(np.float32)
    confident = ((coherence > np.float32(min_coherence)) & (np.abs(slope) < np.float32(max_slope))
                 & (density > np.float32(min_density)) & (jyy > jxx))
    return slope, np.where(confident, coherence, np.float32(0.0)).astype(np.float32)


def texture_correction(estimate):
    if estimate is None:
        return None
    slope, weight, spacing = estimate
    if weight.mean() < MIN_TEXT_WEIGHT:
        return None
    numerator, denominator = gaussian_many([slope * weight, weight], 3.0 * spacing)
    filled = numerator / np.maximum(denominator, 1e-6)
    trust = np.clip(denominator / max(float(quantiles(denominator, [0.9])[0]), 1e-6), 0.0, 1.0)
    filled = filled * trust
    shift = np.cumsum(filled, axis=1)
    row_weight = denominator + 1e-6
    anchor = (shift * row_weight).sum(axis=1, keepdims=True) / row_weight.sum(axis=1, keepdims=True)
    shift = (shift - anchor) * trust
    shift = gaussian(shift, spacing, spacing * VERTICAL_SMOOTHING)
    limit = 1.5 * spacing
    return np.clip(shift, -limit, limit).astype(np.float32), spacing


def dominant_angle(estimate):
    if estimate is None:
        return None
    slope, weight, _ = estimate
    if weight.mean() < DESKEW_MIN_WEIGHT:
        return None
    mask = weight > 0
    angles = np.degrees(np.arctan(slope[mask]))
    weights = weight[mask]
    median = weighted_median(angles, weights)
    agreement = weights[np.abs(angles - median) < 1.5].sum() / weights.sum()
    if agreement < DESKEW_AGREEMENT or abs(median) >= DESKEW_MAX_DEG:
        return None
    return median


def glyph_angle(gray, binary=None, boxes=None):
    samples = line_samples(gray, binary, boxes)
    if len(samples) < MIN_LINES:
        return None
    return weighted_median(np.array([s[3] for s in samples]), np.array([s[4] for s in samples]))


def shear_flow(flow, angle, work_size):
    height, width = flow.shape[-2:]
    ys = np.linspace(-1, 1, height, dtype=np.float32)[:, None]
    xs = np.linspace(-1, 1, width, dtype=np.float32)[None, :]
    shear = float(np.tan(np.radians(angle))) * work_size[1] / work_size[0]
    source_y = ys + np.float32(shear) * xs
    return sample_flow(flow, np.broadcast_to((xs + 1) / 2 * (width - 1), (height, width)), (source_y + 1) / 2 * (height - 1))


def deskew(image, flow, work_size, gray=None, estimate=None, binary=None, boxes=None):
    gray = rectified_gray(image, flow, work_size) if gray is None else gray
    estimate = slope_field(gray, boxes) if estimate is None else estimate
    angle = dominant_angle(estimate)
    if angle is None or abs(angle) < 0.15:
        return flow, None
    other = glyph_angle(gray, binary, boxes)
    if other is not None and abs(other - angle) > 2.0:
        return flow, None
    return shear_flow(flow, angle, work_size), {"angle": round(angle, 2)}


def straighten_texture(image, flow, work_size, gray=None, estimate=None, boxes=None):
    gray = rectified_gray(image, flow, work_size) if gray is None else gray
    estimate = slope_field(gray, boxes) if estimate is None else estimate
    correction = texture_correction(estimate)
    if correction is None:
        return flow, None
    field, spacing = correction
    return shift_flow(flow, field), {"spacing": round(float(spacing), 2), "max_shift": round(float(np.abs(field).max()), 2)}


def straighten_glyphs(image, flow, work_size, gray=None, binary=None, boxes=None):
    gray = rectified_gray(image, flow, work_size) if gray is None else gray
    field = glyph_correction(gray, binary, boxes)
    if field is None:
        return flow, None
    return shift_flow(flow, field), {"max_shift": round(float(np.abs(field).max()), 2)}


def straighten(image, flow, work_size, deskew_text=True, mode="both"):
    info = {}
    gray = rectified_gray(image, flow, work_size)
    binary = binarize(gray)
    boxes = glyphs(binary)
    estimate = slope_field(gray, boxes)
    if deskew_text:
        flow, deskew_info = deskew(image, flow, work_size, gray, estimate, binary, boxes)
        if deskew_info is not None:
            info["deskew"] = deskew_info
            gray, estimate, binary, boxes = None, None, None, None
    if mode in ("texture", "both"):
        if gray is None:
            gray = rectified_gray(image, flow, work_size)
            binary = binarize(gray)
            boxes = glyphs(binary)
        flow, texture_info = straighten_texture(image, flow, work_size, gray, estimate, boxes)
        if texture_info is not None:
            info["texture"] = texture_info
            gray, binary, boxes = None, None, None
    if mode in ("glyph", "both"):
        flow, glyph_info = straighten_glyphs(image, flow, work_size, gray, binary, boxes)
        if glyph_info is not None:
            info["glyph"] = glyph_info
    return flow, info
