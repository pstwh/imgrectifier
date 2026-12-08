import os

import cv2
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


def gaussian_kernel(sigma):
    key = round(float(sigma), 6)
    kernel = _kernel_cache.get(key)
    if kernel is None:
        size = int(round(sigma * 4 * 2 + 1)) | 1
        kernel = cv2.getGaussianKernel(size, sigma, cv2.CV_32F)
        _kernel_cache[key] = kernel
    return kernel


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
    causal, anticausal, denominator, scale = deriche_coefficients(sigma)
    output = np.empty_like(image)
    _native.iir_rows(image, output, causal, anticausal, denominator, int(np.ceil(PAD_SIGMAS * sigma)), scale, THREADS)
    return output


def recursive_axis(image, sigma, axis):
    if sigma < RECURSIVE_MIN_SIGMA or _native is None:
        kernel = gaussian_kernel(sigma)
        identity = np.ones((1, 1), np.float32)
        kx, ky = (kernel, identity) if axis == 1 else (identity, kernel)
        return cv2.sepFilter2D(image, cv2.CV_32F, kx, ky, borderType=cv2.BORDER_REFLECT_101)
    if axis == 1:
        return recursive_rows(image, sigma)
    causal, anticausal, denominator, scale = deriche_coefficients(sigma)
    output = np.empty_like(image)
    _native.iir_columns(image, output, causal, anticausal, denominator, int(np.ceil(PAD_SIGMAS * sigma)), scale, THREADS)
    return output


def gaussian(image, sigma_x, sigma_y=None):
    sigma_y = sigma_x if sigma_y is None else sigma_y
    image = np.ascontiguousarray(image, dtype=np.float32)
    if _native is None or max(sigma_x, sigma_y) < RECURSIVE_MIN_SIGMA:
        return cv2.sepFilter2D(image, cv2.CV_32F, gaussian_kernel(sigma_x), gaussian_kernel(sigma_y), borderType=cv2.BORDER_REFLECT_101)
    return recursive_axis(recursive_axis(image, sigma_x, 1), sigma_y, 0)


def gaussian_many(images, sigma):
    return [gaussian(image, sigma) for image in images]
