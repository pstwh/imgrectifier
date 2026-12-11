import io
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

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
        with Image.open(source) as pil_image:
            return np.ascontiguousarray(np.asarray(ImageOps.exif_transpose(pil_image).convert("RGB"), dtype=np.uint8))
    if isinstance(source, (bytes, bytearray, memoryview)):
        return decode_image(source)
    if hasattr(source, "convert") and hasattr(source, "size"):
        return np.ascontiguousarray(np.asarray(ImageOps.exif_transpose(source).convert("RGB"), dtype=np.uint8))
    raise TypeError(f"unsupported image source: {type(source)!r}")


def decode_image(data):
    try:
        with Image.open(io.BytesIO(bytes(data))) as pil_image:
            return np.ascontiguousarray(np.asarray(ImageOps.exif_transpose(pil_image).convert("RGB"), dtype=np.uint8))
    except Exception as error:
        raise ValueError("could not decode image") from error


def save_image(image, path, quality=92):
    path = Path(path)
    pil_image = Image.fromarray(as_rgb(image))
    if path.suffix.lower() in (".jpg", ".jpeg"):
        pil_image.save(str(path), format="JPEG", quality=int(quality))
    else:
        pil_image.save(str(path))
    return path


def as_rgb(array):
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 2:
        return np.ascontiguousarray(np.repeat(array[..., None], 3, axis=2))
    if array.shape[2] == 4:
        return np.ascontiguousarray(array[..., :3])
    return np.ascontiguousarray(array)


def rgb_to_gray(image_u8):
    r = image_u8[..., 0].astype(np.uint32)
    g = image_u8[..., 1].astype(np.uint32)
    b = image_u8[..., 2].astype(np.uint32)
    return ((r * 9798 + g * 19235 + b * 3735 + 16384) >> 15).astype(np.uint8)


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


def resize_field(field, out_h, out_w, cubic=False):
    channels, in_h, in_w = field.shape
    field = field.astype(np.float32, copy=False)
    if cubic and _native is not None:
        output = np.empty((channels, out_h, out_w), np.float32)
        _native.resize_cubic(np.ascontiguousarray(field), output, THREADS)
        return output
    if cubic:
        return _resize_cubic_numpy(field, out_h, out_w)
    if _native is not None:
        output = np.empty((channels, out_h, out_w), np.float32)
        _native.resize_align(np.ascontiguousarray(field), output, THREADS)
        return output
    top, bottom, wy = _align_taps(out_h, in_h)
    left, right, wx = _align_taps(out_w, in_w)
    wy = wy[None, :, None]
    vertical = ((1 - wy) * field[:, top].astype(np.float64) + wy * field[:, bottom]).astype(np.float32)
    return ((1 - wx) * vertical[:, :, left].astype(np.float64) + wx * vertical[:, :, right]).astype(np.float32)


def _align_positions(out_size, in_size):
    scale = np.float32((in_size - 1) / (out_size - 1)) if out_size > 1 else np.float32(0.0)
    return (scale * np.arange(out_size, dtype=np.float32)).astype(np.float64)


def _align_taps(out_size, in_size, offset=0, limit=None):
    position = _align_positions(out_size, in_size)
    lower = np.clip(np.trunc(position).astype(np.int64), 0, in_size - 1)
    upper = np.where(lower < in_size - 1, lower + 1, lower)
    fraction = position - lower
    if limit is not None:
        lower, upper = np.clip(lower + offset, 0, limit - 1), np.clip(upper + offset, 0, limit - 1)
    return lower, upper, fraction


def _cubic_taps(out_size, in_size):
    a = -0.75
    position = _align_positions(out_size, in_size)
    base = np.floor(position)
    t = position - base
    x = t + 1.0
    far_low = ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
    near_low = ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0
    x = 1.0 - t
    near_high = ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    x = 2.0 - t
    far_high = ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
    weights = np.stack([far_low, near_low, near_high, far_high], axis=-1)
    indices = np.clip(base.astype(np.int64)[:, None] - 1 + np.arange(4)[None, :], 0, in_size - 1)
    return indices, weights


def _resize_cubic_numpy(field, out_h, out_w):
    columns, column_weights = _cubic_taps(out_w, field.shape[2])
    rows, row_weights = _cubic_taps(out_h, field.shape[1])
    horizontal = np.zeros(field.shape[:2] + (out_w,), np.float64)
    for tap in range(4):
        horizontal += column_weights[:, tap] * field[:, :, columns[:, tap]].astype(np.float64)
    vertical = np.zeros((field.shape[0], out_h, out_w), np.float64)
    for tap in range(4):
        vertical += row_weights[None, :, tap, None] * horizontal[:, rows[:, tap]]
    return vertical.astype(np.float32)


def resize_rgb(image, out_h, out_w, area=True):
    in_h, in_w = image.shape[:2]
    if in_h == out_h and in_w == out_w:
        return np.ascontiguousarray(image, dtype=np.uint8)
    image = np.ascontiguousarray(image, dtype=np.uint8)
    if _native is not None:
        output = np.empty((out_h, out_w, 3), np.uint8)
        _native.resize_rgb(image, output, int(area), THREADS)
        return output
    if area and (in_h > out_h or in_w > out_w):
        accumulated, weight_sum = _box_accumulate(image, out_h, out_w)
        inverse = np.where(weight_sum > 0.0, 1.0 / np.where(weight_sum > 0.0, weight_sum, 1.0), 0.0)
        values = np.floor(accumulated * inverse[..., None] + 0.5)
    else:
        values = np.floor(_bilinear_half_pixel(image, out_h, out_w) + 0.5)
    return np.ascontiguousarray(np.clip(values, 0, 255).astype(np.uint8))


def resize_2d(field, out_h, out_w, area=False):
    in_h, in_w = field.shape[:2]
    if in_h == out_h and in_w == out_w:
        return np.ascontiguousarray(field, dtype=np.float32)
    field = np.ascontiguousarray(field, dtype=np.float32)
    if _native is not None:
        output = np.empty((out_h, out_w), np.float32)
        _native.resize_f32(field, output, int(area), THREADS)
        return output
    if area and (in_h > out_h or in_w > out_w):
        accumulated, weight_sum = _box_accumulate(field, out_h, out_w)
        values = np.where(weight_sum > 0.0, accumulated / np.where(weight_sum > 0.0, weight_sum, 1.0), 0.0)
    else:
        values = _bilinear_half_pixel(field, out_h, out_w)
    return np.ascontiguousarray(values.astype(np.float32))


def _box_taps(in_size, out_size):
    scale = float(in_size) / float(out_size)
    start = np.arange(out_size, dtype=np.float64) * scale
    stop = (np.arange(out_size) + 1).astype(np.float64) * scale
    first = np.maximum(np.floor(start).astype(np.int64), 0)
    last = np.minimum(np.ceil(stop).astype(np.int64), in_size)
    count = int(max(1, (last - first).max()))
    indices = first[:, None] + np.arange(count)[None, :]
    weights = np.minimum(indices + 1.0, stop[:, None]) - np.maximum(indices.astype(np.float64), start[:, None])
    weights = np.where((indices < last[:, None]) & (weights > 0.0), weights, 0.0)
    return np.minimum(indices, in_size - 1), weights


def _box_accumulate(source, out_h, out_w):
    rows, row_weights = _box_taps(source.shape[0], out_h)
    cols, col_weights = _box_taps(source.shape[1], out_w)
    accumulated = np.zeros((out_h, out_w) + source.shape[2:], np.float64)
    weight_sum = np.zeros((out_h, out_w), np.float64)
    for ky in range(rows.shape[1]):
        band = source[rows[:, ky]].astype(np.float64)
        for kx in range(cols.shape[1]):
            weight = col_weights[None, :, kx] * row_weights[:, ky, None]
            weight_sum += weight
            expanded = weight[..., None] if source.ndim == 3 else weight
            accumulated += expanded * band[:, cols[:, kx]]
    return accumulated, weight_sum


def _half_pixel_taps(in_size, out_size):
    position = (np.arange(out_size, dtype=np.float64) + 0.5) * (float(in_size) / float(out_size)) - 0.5
    lower = np.floor(position)
    fraction = position - lower
    lower = lower.astype(np.int64)
    return np.clip(lower, 0, in_size - 1), np.clip(lower + 1, 0, in_size - 1), fraction


def _bilinear_half_pixel(source, out_h, out_w):
    top, bottom, wy = _half_pixel_taps(source.shape[0], out_h)
    left, right, wx = _half_pixel_taps(source.shape[1], out_w)
    shape = (1, out_w) + (1,) * (source.ndim - 2)
    wx = wx.reshape(shape)
    wy = wy.reshape((out_h,) + (1,) * (source.ndim - 1))
    upper = source[top].astype(np.float64)
    lower = source[bottom].astype(np.float64)
    upper_row = (1.0 - wx) * upper[:, left] + wx * upper[:, right]
    lower_row = (1.0 - wx) * lower[:, left] + wx * lower[:, right]
    return (1.0 - wy) * upper_row + wy * lower_row


def remap_2d(field, map_x, map_y):
    field = np.ascontiguousarray(field, dtype=np.float32)
    map_x = np.ascontiguousarray(map_x, dtype=np.float32)
    map_y = np.ascontiguousarray(map_y, dtype=np.float32)
    if _native is not None:
        output = np.empty(map_x.shape, np.float32)
        _native.remap_f32(field, map_x, map_y, output, THREADS)
        return output
    h, w = field.shape
    px = np.clip(map_x, 0.0, float(w - 1))
    py = np.clip(map_y, 0.0, float(h - 1))
    x0 = np.floor(px).astype(np.int64)
    y0 = np.floor(py).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    tx = (px - x0).astype(np.float32)
    ty = (py - y0).astype(np.float32)
    top = (1.0 - tx) * field[y0, x0] + tx * field[y0, x1]
    bot = (1.0 - tx) * field[y1, x0] + tx * field[y1, x1]
    return ((1.0 - ty) * top + ty * bot).astype(np.float32)


def _crop_normalize_numpy(image, x0, y0, x1, y1, size):
    height, width = image.shape[:2]
    top, bottom, wy = _align_taps(size, y1 - y0 + 1, y0, height)
    left, right, wx = _align_taps(size, x1 - x0 + 1, x0, width)
    pixels = image.astype(np.float32) * (np.float32(1.0) / np.float32(255.0)) if image.dtype == np.uint8 else image.astype(np.float32)
    upper_rows, lower_rows = pixels[top].astype(np.float64), pixels[bottom].astype(np.float64)
    wx = wx[None, :, None]
    upper = ((1 - wx) * upper_rows[:, left] + wx * upper_rows[:, right]).astype(np.float32)
    lower = ((1 - wx) * lower_rows[:, left] + wx * lower_rows[:, right]).astype(np.float32)
    wy = wy[:, None, None]
    value = ((1 - wy) * upper.astype(np.float64) + wy * lower).astype(np.float32)
    mean = np.array([float(m) for m in MEAN], np.float64)
    std = np.array([float(d) for d in STD], np.float64)
    return np.ascontiguousarray(((value.astype(np.float64) - mean) / std).astype(np.float32).transpose(2, 0, 1))


def model_input(image, box=None, size=448):
    height, width = image.shape[:2]
    x0, y0, x1, y1 = box if box is not None else (0, 0, width - 1, height - 1)
    if _native is not None and image.dtype in (np.uint8, np.float32):
        output = np.empty((3, size, size), np.float32)
        _native.crop_normalize(np.ascontiguousarray(image), output, int(x0), int(y0), int(x1), int(y1), tuple(map(float, MEAN)),
                               tuple(map(float, STD)), THREADS)
        return output
    return _crop_normalize_numpy(image, int(x0), int(y0), int(x1), int(y1), size)


def flow_maps(flow, width, height):
    map_x = np.clip(flow[0], 0.0, 1.0) * np.float32(width - 1)
    map_y = np.clip(flow[1], 0.0, 1.0) * np.float32(height - 1)
    return map_x.astype(np.float32), map_y.astype(np.float32)


def remap(image, flow):
    height, width = image.shape[:2]
    map_x, map_y = flow_maps(flow, width, height)
    if image.ndim == 2:
        return remap_2d(image, map_x, map_y)
    src = to_unit(image) if image.dtype == np.uint8 else image.astype(np.float32, copy=False)
    channels = [remap_2d(src[..., c], map_x, map_y) for c in range(src.shape[2])]
    out = np.stack(channels, axis=-1)
    return to_bytes(out) if image.dtype == np.uint8 else out


def warp(image, flow, out_h=None, out_w=None, gray=False):
    out_h = flow.shape[1] if out_h is None else out_h
    out_w = flow.shape[2] if out_w is None else out_w
    if _native is not None and image.dtype in (np.uint8, np.float32):
        output = np.empty((out_h, out_w) if gray else (out_h, out_w, 3), np.uint8 if gray else np.float32)
        inside = np.empty((out_h, out_w), np.uint8)
        _native.warp(np.ascontiguousarray(image), np.ascontiguousarray(flow, dtype=np.float32), output, inside, int(gray), THREADS)
        return output, inside.view(bool)
    return _warp_numpy(np.ascontiguousarray(image), np.ascontiguousarray(flow, dtype=np.float32), out_h, out_w, gray)


def unwarp(image, flow, out_h=None, out_w=None):
    result, inside = warp(image, flow, out_h, out_w)
    result[~inside] = 1.0
    return result, inside


def unwarp_u8(image, flow, out_h=None, out_w=None, fill=255):
    out_h = flow.shape[1] if out_h is None else out_h
    out_w = flow.shape[2] if out_w is None else out_w
    if _native is not None and image.dtype == np.uint8:
        output = np.empty((out_h, out_w, 3), np.uint8)
        inside = np.empty((out_h, out_w), np.uint8)
        _native.warp_u8(np.ascontiguousarray(image), np.ascontiguousarray(flow, dtype=np.float32), output, inside, int(fill), THREADS)
        return output, inside.view(bool)
    return _warp_u8_numpy(np.ascontiguousarray(image, dtype=np.uint8), np.ascontiguousarray(flow, dtype=np.float32), out_h, out_w, fill)


def _flow_taps(out_size, flow_size):
    scale = float(np.float32((flow_size - 1) / (out_size - 1))) if out_size > 1 else 0.0
    position = (scale * np.arange(out_size, dtype=np.float64)).astype(np.float32).astype(np.float64)
    lower = np.clip(np.trunc(position).astype(np.int64), 0, flow_size - 1)
    upper = np.where(lower < flow_size - 1, lower + 1, lower)
    return lower, upper, position - lower


def _flow_corners(flow, out_h, out_w):
    top, bottom, wy = _flow_taps(out_h, flow.shape[1])
    left, right, wx = _flow_taps(out_w, flow.shape[2])
    return [(plane[top][:, left], plane[top][:, right], plane[bottom][:, left], plane[bottom][:, right]) for plane in flow], wy[:, None], wx[None, :]


def _pixel_taps(position, size):
    lower = np.minimum(np.trunc(position).astype(np.int64), size - 1)
    upper = np.where(lower < size - 1, lower + 1, lower)
    return lower, upper, position - lower.astype(position.dtype)


def _warp_numpy(image, flow, out_h, out_w, gray):
    corners, wy, wx = _flow_corners(flow, out_h, out_w)
    u, v = [(1 - wy) * ((1 - wx) * a + wx * b) + wy * ((1 - wx) * c + wx * d) for a, b, c, d in corners]
    inside = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
    height, width = image.shape[:2]
    u = np.clip(np.nan_to_num(u, nan=0.0), 0.0, 1.0)
    v = np.clip(np.nan_to_num(v, nan=0.0), 0.0, 1.0)
    x0, x1, tx = _pixel_taps(u * float(width - 1), width)
    y0, y1, ty = _pixel_taps(v * float(height - 1), height)
    pixels = image.astype(np.float32) * (np.float32(1.0) / np.float32(255.0)) if image.dtype == np.uint8 else image.astype(np.float32)
    tx, ty = tx[..., None], ty[..., None]
    top = (1 - tx) * pixels[y0, x0] + tx * pixels[y0, x1]
    bottom = (1 - tx) * pixels[y1, x0] + tx * pixels[y1, x1]
    values = ((1 - ty) * top + ty * bottom).astype(np.float32)
    if not gray:
        return np.ascontiguousarray(values), inside
    channel = (np.clip(values, np.float32(0.0), np.float32(1.0)) * np.float32(255.0)).astype(np.int64)
    luma = (channel[..., 0] * 9798 + channel[..., 1] * 19235 + channel[..., 2] * 3735 + 16384) >> 15
    return np.ascontiguousarray(luma.astype(np.uint8)), inside


def _warp_u8_numpy(image, flow, out_h, out_w, fill):
    corners, wy, wx = _flow_corners(flow, out_h, out_w)
    wyf, wxf = wy.astype(np.float32), wx.astype(np.float32)
    one = np.float32(1.0)
    u, v = [(one - wyf) * ((one - wxf) * a + wxf * b) + wyf * ((one - wxf) * c + wxf * d) for a, b, c, d in corners]
    inside = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
    height, width = image.shape[:2]
    u = np.where(inside, u, np.float32(0.0))
    v = np.where(inside, v, np.float32(0.0))
    x0, x1, tx = _pixel_taps(u * np.float32(width - 1), width)
    y0, y1, ty = _pixel_taps(v * np.float32(height - 1), height)
    pixels = image.astype(np.float32)
    tx, ty = tx[..., None], ty[..., None]
    top = (one - tx) * pixels[y0, x0] + tx * pixels[y0, x1]
    bottom = (one - tx) * pixels[y1, x0] + tx * pixels[y1, x1]
    values = np.floor((one - ty) * top + ty * bottom + np.float32(0.5))
    output = np.clip(values, 0, 255).astype(np.uint8)
    output[~inside] = np.uint8(min(max(int(fill), 0), 255))
    return np.ascontiguousarray(output), inside
