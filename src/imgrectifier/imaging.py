import os
from pathlib import Path

import cv2
import numpy as np

from ._threads import default_native_threads

try:
    from . import _native
except ImportError:
    _native = None
if os.environ.get("IMGRECTIFIER_DISABLE_NATIVE"):
    _native = None

THREADS = default_native_threads()

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
BYTE_TO_UNIT = np.arange(256, dtype=np.float32) / np.float32(255)


def load_image(source):
    if isinstance(source, np.ndarray):
        return as_rgb(source)
    if isinstance(source, (str, Path)):
        data = np.fromfile(str(source), dtype=np.uint8)
        return decode_image(data)
    if isinstance(source, (bytes, bytearray, memoryview)):
        return decode_image(np.frombuffer(source, dtype=np.uint8))
    if hasattr(source, "convert") and hasattr(source, "size"):
        from PIL import ImageOps
        return np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
    raise TypeError(f"unsupported image source: {type(source)!r}")


def decode_image(data):
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("could not decode image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def as_rgb(array):
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 2:
        return np.repeat(array[..., None], 3, axis=2)
    if array.shape[2] == 4:
        return np.ascontiguousarray(array[..., :3])
    return np.ascontiguousarray(array)


def quantiles(values, qs):
    values = np.ascontiguousarray(values, dtype=np.float32).ravel()
    count = len(values)
    positions = [q * (count - 1) for q in qs]
    ranks = sorted({int(np.floor(p)) for p in positions} | {int(np.ceil(p)) for p in positions})
    if _native is not None:
        selected = dict(zip(ranks, _native.quantiles(values, ranks, THREADS)))
    else:
        ordered = np.partition(values, ranks)
        selected = {rank: float(ordered[rank]) for rank in ranks}
    results = []
    for position in positions:
        low, high = int(np.floor(position)), int(np.ceil(position))
        results.append(selected[low] + (selected[high] - selected[low]) * (position - low))
    return results


def to_unit(image_u8):
    return BYTE_TO_UNIT[image_u8]


def to_bytes(image):
    return (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)


def align_corners_positions(out_size, in_size):
    if out_size == 1:
        return np.zeros(1, np.float32)
    scale = np.float32((in_size - 1) / (out_size - 1))
    return np.arange(out_size, dtype=np.float32) * scale


def linear_taps(positions, in_size):
    lower = np.floor(positions).astype(np.int64)
    lower = np.clip(lower, 0, in_size - 1)
    fraction = (positions - lower).astype(np.float32)
    upper = np.where(lower < in_size - 1, lower + 1, lower)
    return lower, upper, fraction


def interpolation_matrix(out_size, in_size):
    lower, upper, fraction = linear_taps(align_corners_positions(out_size, in_size), in_size)
    matrix = np.zeros((out_size, in_size), np.float32)
    rows = np.arange(out_size)
    np.add.at(matrix, (rows, lower), 1.0 - fraction)
    np.add.at(matrix, (rows, upper), fraction)
    return matrix


def cubic_weights(fraction, a=-0.75):
    def near(x):
        return ((a + 2) * x - (a + 3)) * x * x + 1

    def far(x):
        return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a

    return np.stack([far(fraction + 1), near(fraction), near(1 - fraction), far(2 - fraction)], axis=-1)


def cubic_matrix(out_size, in_size):
    positions = align_corners_positions(out_size, in_size)
    base = np.floor(positions).astype(np.int64)
    weights = cubic_weights((positions - base).astype(np.float32))
    matrix = np.zeros((out_size, in_size), np.float32)
    rows = np.arange(out_size)
    for offset in range(4):
        np.add.at(matrix, (rows, np.clip(base - 1 + offset, 0, in_size - 1)), weights[:, offset])
    return matrix


def resize_field(field, out_h, out_w, cubic=False):
    channels, in_h, in_w = field.shape
    field = field.astype(np.float32, copy=False)
    if cubic and _native is not None:
        output = np.empty((channels, out_h, out_w), np.float32)
        _native.resize_cubic(np.ascontiguousarray(field), output, THREADS)
        return output
    if cubic:
        rows = cubic_matrix(out_h, in_h)
        columns = cubic_matrix(out_w, in_w).T
        return np.einsum("oh,chw,wp->cop", rows, field, columns, optimize=True).astype(np.float32)
    if _native is not None:
        output = np.empty((channels, out_h, out_w), np.float32)
        _native.resize_align(np.ascontiguousarray(field), output, THREADS)
        return output
    top, bottom, wy = linear_taps(align_corners_positions(out_h, in_h), in_h)
    left, right, wx = linear_taps(align_corners_positions(out_w, in_w), in_w)
    wy = wy[None, :, None]
    rows = field[:, top] * (1 - wy) + field[:, bottom] * wy
    wx = wx[None, None, :]
    return (rows[:, :, left] * (1 - wx) + rows[:, :, right] * wx).astype(np.float32)


def sample_region(image, x0, y0, x1, y1, out_h, out_w):
    height, width = image.shape[:2]
    ys = align_corners_positions(out_h, y1 - y0 + 1)
    xs = align_corners_positions(out_w, x1 - x0 + 1)
    top, bottom, wy = linear_taps(ys, y1 - y0 + 1)
    left, right, wx = linear_taps(xs, x1 - x0 + 1)
    top, bottom = np.clip(top + y0, 0, height - 1), np.clip(bottom + y0, 0, height - 1)
    left, right = np.clip(left + x0, 0, width - 1), np.clip(right + x0, 0, width - 1)
    upper_rows, lower_rows = image.take(top, axis=0), image.take(bottom, axis=0)
    corners = [rows.take(columns, axis=1) for rows in (upper_rows, lower_rows) for columns in (left, right)]
    if image.dtype == np.uint8:
        corners = [to_unit(corner) for corner in corners]
    wy = wy[:, None, None]
    wx = wx[None, :, None]
    upper = corners[0] * (1 - wx) + corners[1] * wx
    lower = corners[2] * (1 - wx) + corners[3] * wx
    return upper * (1 - wy) + lower * wy


def normalize(image):
    return ((image - MEAN) / STD).transpose(2, 0, 1)


def model_input(image, box=None, size=448):
    height, width = image.shape[:2]
    x0, y0, x1, y1 = box if box is not None else (0, 0, width - 1, height - 1)
    if _native is not None and image.dtype in (np.uint8, np.float32):
        output = np.empty((3, size, size), np.float32)
        _native.crop_normalize(np.ascontiguousarray(image), output, int(x0), int(y0), int(x1), int(y1), tuple(map(float, MEAN)),
                               tuple(map(float, STD)), THREADS)
        return output
    return normalize(sample_region(image, x0, y0, x1, y1, size, size)).astype(np.float32)


def flow_maps(flow, width, height):
    map_x = np.clip(flow[0], 0.0, 1.0) * np.float32(width - 1)
    map_y = np.clip(flow[1], 0.0, 1.0) * np.float32(height - 1)
    return map_x.astype(np.float32), map_y.astype(np.float32)


def inside_mask(flow):
    return (flow[0] >= 0.0) & (flow[0] <= 1.0) & (flow[1] >= 0.0) & (flow[1] <= 1.0)


def remap(image, flow, interpolation=cv2.INTER_LINEAR):
    height, width = image.shape[:2]
    map_x, map_y = flow_maps(flow, width, height)
    return cv2.remap(image, map_x, map_y, interpolation, borderMode=cv2.BORDER_REPLICATE)


def warp(image, flow, out_h=None, out_w=None, gray=False):
    out_h = flow.shape[1] if out_h is None else out_h
    out_w = flow.shape[2] if out_w is None else out_w
    if _native is not None and image.dtype in (np.uint8, np.float32):
        output = np.empty((out_h, out_w) if gray else (out_h, out_w, 3), np.uint8 if gray else np.float32)
        inside = np.empty((out_h, out_w), np.uint8)
        _native.warp(np.ascontiguousarray(image), np.ascontiguousarray(flow, dtype=np.float32), output, inside, int(gray), THREADS)
        return output, inside.view(bool)
    if (out_h, out_w) != flow.shape[1:]:
        flow = resize_field(flow, out_h, out_w)
    sampled = remap(image, flow)
    if gray:
        return cv2.cvtColor(sampled, cv2.COLOR_RGB2GRAY), inside_mask(flow)
    return (to_unit(sampled) if sampled.dtype == np.uint8 else sampled), inside_mask(flow)


def unwarp(image, flow, out_h=None, out_w=None):
    result, inside = warp(image, flow, out_h, out_w)
    result[~inside] = 1.0
    return result, inside
