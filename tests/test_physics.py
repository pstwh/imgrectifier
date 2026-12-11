import sys

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw
import pytest

import imgrectifier
from imgrectifier import _native, physics


def test_no_opencv_imported():
    assert "cv2" not in sys.modules


def test_banded_cholesky_matches_dense_solve():
    rng = np.random.default_rng(7)
    n = 48
    bw = 8
    dense = np.zeros((n, n), dtype=np.float64)
    rhs_dense = np.zeros(n, dtype=np.float64)
    band = np.zeros((n, bw + 1), dtype=np.float64)
    rhs = np.zeros(n, dtype=np.float64)

    cols = np.column_stack([np.arange(n, dtype=np.int32)])
    vals = np.ones((n, 1), dtype=np.float64)
    beq = rng.standard_normal(n)
    w = np.full(n, 2.0, dtype=np.float64)
    for i in range(n):
        dense[i, i] += w[i]
        rhs_dense[i] += w[i] * beq[i]
    if _native is not None:
        _native.accumulate_banded(band, rhs, cols, vals, beq, w)
    else:
        physics._accumulate_banded_numpy(band, rhs, cols, vals, beq, w)

    m = n - 2
    cols3 = np.ascontiguousarray(np.column_stack([np.arange(m), np.arange(m) + 1, np.arange(m) + 2]), np.int32)
    vals3 = np.broadcast_to(np.array([1.0, -2.0, 1.0]), (m, 3)).copy()
    beq3 = np.zeros(m, dtype=np.float64)
    w3 = np.full(m, 5.0, dtype=np.float64)
    for e in range(m):
        c = cols3[e]
        v = vals3[e]
        dense[np.ix_(c, c)] += w3[e] * np.outer(v, v)
    if _native is not None:
        _native.accumulate_banded(band, rhs, cols3, vals3, beq3, w3)
    else:
        physics._accumulate_banded_numpy(band, rhs, cols3, vals3, beq3, w3)

    band_np = band.copy()
    rhs_np = rhs.copy()
    if _native is not None:
        _native.solve_banded_spd(band, rhs)
    else:
        physics._solve_banded_numpy(band, rhs)
    physics._solve_banded_numpy(band_np, rhs_np)

    expected = np.linalg.solve(dense, rhs_dense)
    assert np.abs(rhs - expected).max() < 1e-11
    assert np.abs(rhs_np - expected).max() < 1e-11


def test_edt_nearest_exact_euclidean():
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10, 15] = 1
    mask[50, 40] = 1
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    d0 = np.hypot(yy - 10, xx - 15)
    d1 = np.hypot(yy - 50, xx - 40)
    expected = np.minimum(d0, d1)
    dist, ny, nx = physics.edt_nearest(mask)
    assert np.abs(dist - expected).max() < 1e-4
    recomputed = np.hypot(yy - ny, xx - nx)
    assert np.abs(recomputed - expected).max() < 1e-5


def test_flat_scan_preserves_full_frame(rectifier):
    canvas = Image.new("RGB", (650, 900), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    for idx in range(12):
        y = 120 + idx * 55
        draw.rectangle([70, y, 560, y + 14], fill=(25, 25, 25))
    page = np.asarray(canvas, dtype=np.uint8)
    out = rectifier.rectify(page, output_size=900, orientation_fix=False)
    assert out.info.get("flat_guard") is True
    assert bool(out.inside.all())
    corners = np.array(out.info["corners"])
    assert np.allclose(corners, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], atol=1e-3)


def test_camera_photo_not_flat_guarded(result):
    assert result.info.get("flat_guard") is False
    assert result.info.get("refined") is True


def test_color_correction_without_opencv(rectifier, example_path):
    out = rectifier.rectify(example_path, output_size=640, color_correction=True, text_straightening=False, orientation_fix=False)
    assert out.image.dtype == np.uint8
    assert max(out.image.shape[:2]) <= 640
    assert out.inside.mean() > 0.9


def test_no_refine_mode(example_path):
    rec = imgrectifier.Rectifier(device="cpu", refine=False)
    out = rec.rectify(example_path, output_size=640, text_straightening=False, orientation_fix=False)
    assert max(out.image.shape[:2]) == 640
    assert out.inside.mean() > 0.95


@pytest.mark.skipif("CUDAExecutionProvider" not in ort.get_available_providers(), reason="CUDA not available")
def test_cuda_matches_cpu(example_path, result):
    cuda_rec = imgrectifier.Rectifier(device="cuda")
    cuda_res = cuda_rec.rectify(example_path)
    assert cuda_res.orientation == result.orientation
    assert abs(cuda_res.image.shape[0] - result.image.shape[0]) <= 8
    assert abs(cuda_res.image.shape[1] - result.image.shape[1]) <= 8
    assert cuda_res.inside.mean() > 0.95
