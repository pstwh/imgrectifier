import os

import numpy as np

from ._threads import default_native_threads

try:
    from . import _native
except ImportError:
    _native = None
if os.environ.get("IMGRECTIFIER_DISABLE_NATIVE"):
    _native = None

DERICHE_ALPHA = [complex(1.680, -3.735) / 2, complex(1.680, 3.735) / 2, complex(-0.6803, 0.2598) / 2, complex(-0.6803, -0.2598) / 2]
DERICHE_LAMBDA = [complex(-1.783, 0.6318), complex(-1.783, -0.6318), complex(-1.723, 1.997), complex(-1.723, -1.997)]
RECURSIVE_MIN_SIGMA = float(os.environ.get("IMGRECTIFIER_RECURSIVE_MIN_SIGMA", "14"))
PAD_SIGMAS = 7.0
THREADS = default_native_threads()

_kernel_cache = {}
_deriche_cache = {}
_SOBEL_DIFF = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
_SOBEL_SMOOTH = np.array([1.0, 2.0, 1.0], dtype=np.float32)


def gaussian_kernel(sigma, ksize=None):
    size = int(ksize) if ksize is not None else (int(round(sigma * 4 * 2 + 1)) | 1)
    key = (size, round(float(sigma), 6))
    kernel = _kernel_cache.get(key)
    if kernel is None:
        half = size // 2
        xs = np.arange(-half, half + 1, dtype=np.float64)
        k = np.exp(-0.5 * (xs / max(float(sigma), 1e-6)) ** 2)
        k /= k.sum()
        kernel = np.ascontiguousarray(k, dtype=np.float32)
        _kernel_cache[key] = kernel
    return kernel


def _border_indices(positions, length, replicate):
    if replicate:
        return np.clip(positions, 0, length - 1)
    if length == 1:
        return np.zeros_like(positions)
    period = 2 * (length - 1)
    positions = positions % period
    return np.where(positions >= length, period - positions, positions)


def _sep_conv_numpy(image, kx, ky, replicate):
    height, width = image.shape
    horizontal = np.zeros((height, width), np.float64)
    columns = np.arange(width)
    for tap in range(len(kx)):
        source = _border_indices(columns + tap - len(kx) // 2, width, replicate)
        horizontal += np.float64(kx[tap]) * image[:, source].astype(np.float64)
    horizontal = horizontal.astype(np.float32)
    output = np.zeros((height, width), np.float32)
    rows = np.arange(height)
    for tap in range(len(ky)):
        source = _border_indices(rows + tap - len(ky) // 2, height, replicate)
        output += ky[tap] * horizontal[source]
    return output


def _deriche_axis0(image, sigma):
    causal, anticausal, denominator, scale = deriche_coefficients(sigma)
    b0, b1, b2, b3 = causal
    c0, c1, c2, c3 = anticausal
    a0, a1, a2, a3 = denominator
    length, width = image.shape
    pad = int(np.ceil(PAD_SIGMAS * sigma))
    lookup = _border_indices(np.arange(length + 2 * pad) - pad, length, False)
    lines = image.astype(np.float64)
    zero = np.zeros(width, np.float64)
    forward = np.empty((length, width), np.float64)
    x0 = x1 = x2 = x3 = y0 = y1 = y2 = y3 = zero
    for index in range(length + 2 * pad):
        x3, x2, x1, x0 = x2, x1, x0, lines[lookup[index]]
        value = b0 * x0 + b1 * x1 + b2 * x2 + b3 * x3 - a0 * y0 - a1 * y1 - a2 * y2 - a3 * y3
        y3, y2, y1, y0 = y2, y1, y0, value
        if pad <= index < pad + length:
            forward[index - pad] = value
    output = np.empty((length, width), np.float32)
    x0 = x1 = x2 = x3 = y0 = y1 = y2 = y3 = zero
    for index in range(length + 2 * pad - 1, -1, -1):
        value = c0 * x0 + c1 * x1 + c2 * x2 + c3 * x3 - a0 * y0 - a1 * y1 - a2 * y2 - a3 * y3
        y3, y2, y1, y0 = y2, y1, y0, value
        x3, x2, x1, x0 = x2, x1, x0, lines[lookup[index]]
        if pad <= index < pad + length:
            output[index - pad] = scale * (forward[index - pad] + value)
    return output


def sep_conv_2d(image, kx, ky, replicate=False):
    image = np.ascontiguousarray(image, dtype=np.float32)
    kx = np.ascontiguousarray(kx, dtype=np.float32).ravel()
    ky = np.ascontiguousarray(ky, dtype=np.float32).ravel()
    if _native is not None:
        output = np.empty_like(image)
        _native.sep_conv_2d(image, kx, ky, output, int(replicate), THREADS)
        return output
    return _sep_conv_numpy(image, kx, ky, replicate)


def sobel_xy(image):
    gx = sep_conv_2d(image, _SOBEL_DIFF, _SOBEL_SMOOTH, replicate=False)
    gy = sep_conv_2d(image, _SOBEL_SMOOTH, _SOBEL_DIFF, replicate=False)
    return gx, gy


def gaussian_blur(image, ksize, sigma):
    k = gaussian_kernel(sigma, ksize=ksize)
    return sep_conv_2d(image, k, k, replicate=False)


def deriche_coefficients(sigma):
    key = round(float(sigma), 6)
    cached = _deriche_cache.get(key)
    if cached is not None:
        return cached
    poles = np.exp(np.array(DERICHE_LAMBDA) / sigma)
    alphas = np.array(DERICHE_ALPHA)
    denominator = np.poly(poles)
    causal = np.zeros(4, complex)
    anticausal = np.zeros(5, complex)
    for k in range(4):
        others = np.poly(np.delete(poles, k))
        causal[:len(others)] += alphas[k] * others
        anticausal[1:] += alphas[k] * poles[k] * others
    denominator, causal, anticausal = denominator.real, causal.real, anticausal.real[1:]
    gain = (causal.sum() + anticausal.sum()) / denominator.sum()
    cached = (tuple(causal), tuple(anticausal), tuple(denominator[1:]), 1.0 / gain)
    _deriche_cache[key] = cached
    return cached


def recursive_rows(image, sigma):
    if _native is None:
        return np.ascontiguousarray(_deriche_axis0(np.ascontiguousarray(image.T), sigma).T)
    causal, anticausal, denominator, scale = deriche_coefficients(sigma)
    output = np.empty_like(image)
    _native.iir_rows(image, output, causal, anticausal, denominator, int(np.ceil(PAD_SIGMAS * sigma)), scale, THREADS)
    return output


def recursive_axis(image, sigma, axis):
    if sigma < RECURSIVE_MIN_SIGMA:
        kernel = gaussian_kernel(sigma)
        identity = np.ones(1, np.float32)
        kx, ky = (kernel, identity) if axis == 1 else (identity, kernel)
        return sep_conv_2d(image, kx, ky, replicate=False)
    if axis == 1:
        return recursive_rows(image, sigma)
    if _native is None:
        return _deriche_axis0(image, sigma)
    causal, anticausal, denominator, scale = deriche_coefficients(sigma)
    output = np.empty_like(image)
    _native.iir_columns(image, output, causal, anticausal, denominator, int(np.ceil(PAD_SIGMAS * sigma)), scale, THREADS)
    return output


def gaussian(image, sigma_x, sigma_y=None):
    sigma_y = sigma_x if sigma_y is None else sigma_y
    image = np.ascontiguousarray(image, dtype=np.float32)
    if max(sigma_x, sigma_y) < RECURSIVE_MIN_SIGMA:
        return sep_conv_2d(image, gaussian_kernel(sigma_x), gaussian_kernel(sigma_y), replicate=False)
    return recursive_axis(recursive_axis(image, sigma_x, 1), sigma_y, 0)


def gaussian_many(images, sigma):
    return [gaussian(image, sigma) for image in images]
