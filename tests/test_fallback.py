import importlib

import numpy as np
import pytest

import imgrectifier
from imgrectifier import blur, imaging, text
from imgrectifier.refine import MeshRefiner

MODULES = [importlib.import_module(f"imgrectifier.{name}")
           for name in ("imaging", "refine", "physics", "color", "geometry", "glyphs", "text", "orientation", "blur")]
NATIVE = imaging._native

pytestmark = pytest.mark.skipif(NATIVE is None, reason="native extension not built")


def run_both(call, monkeypatch):
    native = call()
    with monkeypatch.context() as patch:
        for module in MODULES:
            if hasattr(module, "_native"):
                patch.setattr(module, "_native", None)
        fallback = call()
    return native, fallback


def assert_identical(native, fallback):
    native = native if isinstance(native, tuple) else (native,)
    fallback = fallback if isinstance(fallback, tuple) else (fallback,)
    assert len(native) == len(fallback)
    for left, right in zip(native, fallback):
        assert np.array_equal(left, right)


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(0)


@pytest.mark.parametrize("shape", [(37, 23), (5, 5), (1, 9)])
def test_blurs(rng, monkeypatch, shape):
    image = rng.random(shape, dtype=np.float32)
    kernel = rng.normal(size=7).astype(np.float32)
    for call in (lambda: blur.sep_conv_2d(image, kernel, kernel[::-1].copy()),
                 lambda: blur.sep_conv_2d(image, kernel, kernel, replicate=True),
                 lambda: blur.gaussian(image, 2.0),
                 lambda: blur.gaussian(image, 22.5, 3.0),
                 lambda: blur.gaussian(image, 61.0)):
        assert_identical(*run_both(call, monkeypatch))


@pytest.mark.parametrize("sizes", [(553, 1280, 300, 700), (720, 1280, 960, 960), (5, 7, 13, 11)])
def test_resizes(rng, monkeypatch, sizes):
    in_h, in_w, out_h, out_w = sizes
    image = rng.integers(0, 256, (in_h, in_w, 3), dtype=np.uint8)
    field = rng.normal(size=(2, in_h, in_w)).astype(np.float32)
    for area in (True, False):
        assert_identical(*run_both(lambda: imaging.resize_rgb(image, out_h, out_w, area), monkeypatch))
        assert_identical(*run_both(lambda: imaging.resize_2d(field[0], out_h, out_w, area), monkeypatch))
    for cubic in (True, False):
        assert_identical(*run_both(lambda: imaging.resize_field(field, out_h, out_w, cubic), monkeypatch))


def test_crops_and_warps(rng, monkeypatch):
    image = rng.integers(0, 256, (300, 200, 3), dtype=np.uint8)
    for box in (None, (10, 5, 120, 90), (-20, -10, 230, 305)):
        assert_identical(*run_both(lambda: imaging.model_input(image, box, 64), monkeypatch))
    rows, cols = np.meshgrid(np.linspace(-0.05, 1.05, 33), np.linspace(-0.05, 1.05, 33), indexing="ij")
    flow = np.stack([cols + 0.03 * np.sin(5 * rows), rows + 0.03 * np.cos(4 * cols)]).astype(np.float32)
    assert_identical(*run_both(lambda: imaging.warp(image, flow, 77, 91), monkeypatch))
    assert_identical(*run_both(lambda: imaging.warp(image, flow, 77, 91, gray=True), monkeypatch))
    assert_identical(*run_both(lambda: imaging.unwarp_u8(image, flow, 77, 91), monkeypatch))


def test_structure_slope(rng):
    jxx, jyy = (np.abs(rng.normal(size=4096)).astype(np.float32) for _ in range(2))
    jxy = rng.normal(size=4096).astype(np.float32)
    jxy[::7], jxx[::11] = 0, jyy[::11]
    jxy[::13] = -0.0
    jxx[5::17] = jyy[5::17] + 1
    density = rng.uniform(0, 0.1, 4096).astype(np.float32)
    slope, weight = np.empty_like(jxx), np.empty_like(jxx)
    NATIVE.structure_slope(jxx, jyy, jxy, density, slope, weight, text.MIN_COHERENCE, float(text.MAX_SLOPE), 0.05, 1)
    assert_identical((slope, weight), text.structure_slope_numpy(jxx, jyy, jxy, density, text.MIN_COHERENCE, text.MAX_SLOPE, 0.05))


def test_refiner_kernels(rng, monkeypatch, rectifier):
    refiner = MeshRefiner(rectifier.runner, rectifier.config)
    photo = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
    rows, cols = np.meshgrid(np.linspace(-0.1, 1.1, 48), np.linspace(-0.15, 1.05, 48), indexing="ij")
    flow = np.stack([cols, rows + 0.02 * np.sin(4 * cols)]).astype(np.float32)
    residual = rng.normal(0, 0.02, (2, 40, 40)).astype(np.float32)
    native, fallback = run_both(lambda: refiner._view_inputs(photo, flow, 40, 0.1), monkeypatch)
    assert native[:2] == fallback[:2]
    for key in native[2]:
        assert np.array_equal(native[2][key], fallback[2][key])
    assert_identical(*run_both(lambda: MeshRefiner._compose(flow, residual, 5, 58), monkeypatch))


def test_pipeline_is_identical_without_native(monkeypatch, example_path):
    rectifier = imgrectifier.Rectifier(device="cpu")
    native, fallback = run_both(lambda: rectifier.rectify(example_path, output_size=640), monkeypatch)
    assert np.array_equal(native.image, fallback.image)
    assert np.array_equal(native.flow, fallback.flow)
    assert native.orientation == fallback.orientation
