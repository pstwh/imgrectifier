import numpy as np

from .imaging import THREADS, _native, quantiles, resize_2d, resize_field, to_unit


def polynomial_basis(height, width, degree):
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    xs = xs / max(width - 1, 1) * 2 - 1
    ys = ys / max(height - 1, 1) * 2 - 1
    terms = [xs ** i * ys ** j for i in range(degree + 1) for j in range(degree + 1 - i)]
    return np.stack(terms, axis=-1).reshape(-1, len(terms))


def robust_surface(values, weight, basis, iterations=6, dark_tolerance=0.06):
    weight = weight.astype(np.float64).copy()
    coefficients = np.zeros(basis.shape[1])
    for _ in range(iterations):
        if weight.sum() < basis.shape[1] * 4:
            return None
        weighted_basis = basis * weight[:, None]
        coefficients = np.linalg.solve(weighted_basis.T @ basis, weighted_basis.T @ values)
        residual = values - basis @ coefficients
        scale = max(float(np.median(np.abs(residual[weight > 0]))) * 1.5, 0.01)
        weight = weight * np.where(residual < -dark_tolerance, 0.0, 1.0 / (1.0 + (residual / (3 * scale)) ** 2))
    return coefficients


def bilinear_grid_matrix(height, width, grid):
    ys = np.linspace(0, grid - 1, height, dtype=np.float32)
    xs = np.linspace(0, grid - 1, width, dtype=np.float32)
    y0 = np.minimum(ys.astype(int), grid - 2)
    x0 = np.minimum(xs.astype(int), grid - 2)
    fy, fx = ys - y0, xs - x0
    yy0, xx0 = np.meshgrid(y0, x0, indexing="ij")
    ffy, ffx = np.meshgrid(fy, fx, indexing="ij")
    columns, weights = [], []
    for dy, wy in ((0, 1 - ffy), (1, ffy)):
        for dx, wx in ((0, 1 - ffx), (1, ffx)):
            columns.append(((yy0 + dy) * grid + xx0 + dx).ravel())
            weights.append((wy * wx).ravel())
    return np.stack(columns, axis=1), np.stack(weights, axis=1).astype(np.float64), grid * grid


def apply_grid(matrix, solution):
    columns, weights, _ = matrix
    return (weights * solution[columns]).sum(axis=1)


def grid_laplacian(grid):
    rows = []
    for y in range(grid):
        for x in range(grid):
            for dy, dx in ((0, 1), (1, 0)):
                if y + 2 * dy < grid and x + 2 * dx < grid:
                    row = np.zeros(grid * grid, np.float64)
                    row[y * grid + x] += 1.0
                    row[(y + dy) * grid + x + dx] -= 2.0
                    row[(y + 2 * dy) * grid + x + 2 * dx] += 1.0
                    rows.append(row)
    return np.stack(rows)


def robust_grid_surface(values, weight, matrix, laplacian, smoothness, iterations=6):
    columns, weights, size = matrix
    values = values.astype(np.float64)
    weight = weight.astype(np.float64).copy()
    regulariser = laplacian.T @ laplacian
    identity = 1e-6 * np.eye(size)
    pair_index = (columns[:, :, None] * size + columns[:, None, :]).reshape(-1)
    pair_weight = (weights[:, :, None] * weights[:, None, :]).reshape(len(columns), -1)
    solution = None
    for _ in range(iterations):
        if weight.sum() < 50:
            return None
        system = np.bincount(pair_index, (pair_weight * weight[:, None]).reshape(-1), minlength=size * size).reshape(size, size)
        system += smoothness * weight.sum() / size * regulariser + identity
        rhs = np.bincount(columns.reshape(-1), (weights * (weight * values)[:, None]).reshape(-1), minlength=size)
        solution = np.linalg.solve(system, rhs)
        residual = values - apply_grid(matrix, solution)
        scale = max(float(np.median(np.abs(residual[weight > 0]))) * 1.5, 0.01)
        weight = weight * (1.0 / (1.0 + (residual / (2.5 * scale)) ** 2))
    return apply_grid(matrix, solution).astype(np.float32)


def ellipse_kernel(side):
    r = side // 2
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    denom = max(float(r), 1.0)
    return (((yy / denom) ** 2 + (xx / denom) ** 2) <= 1.0 + 1e-6).astype(np.uint8)


def ellipse_rectangles(kernel):
    center_y, center_x = kernel.shape[0] // 2, kernel.shape[1] // 2
    widths = {}
    for row in range(kernel.shape[0]):
        columns = np.flatnonzero(kernel[row])
        if len(columns):
            half = int(columns.max() - center_x)
            widths[half] = max(widths.get(half, 0), abs(row - center_y))
    return [(2 * max(h for w, h in widths.items() if w >= half) + 1, 2 * half + 1) for half in sorted(widths)]


def _morph_rect_numpy(image, kh, kw, is_dilate):
    op = np.maximum if is_dilate else np.minimum
    h, w = image.shape[:2]
    rx = kw // 2
    ry = kh // 2
    px = np.pad(image, ((0, 0), (rx, kw - 1 - rx), (0, 0)), mode="edge")
    tmp = px[:, :w, :].copy()
    for i in range(1, kw):
        op(tmp, px[:, i:i + w, :], out=tmp)
    py = np.pad(tmp, ((ry, kh - 1 - ry), (0, 0), (0, 0)), mode="edge")
    out = py[:h, :, :].copy()
    for i in range(1, kh):
        op(out, py[i:i + h, :, :], out=out)
    return out


def morph_rect(image, kh, kw, is_dilate):
    image = np.ascontiguousarray(image, dtype=np.float32)
    if _native is not None:
        out = np.empty_like(image)
        _native.morph_rect_f32(image, out, int(kh), int(kw), int(is_dilate), THREADS)
        return out
    return _morph_rect_numpy(image, kh, kw, is_dilate)


def close_ellipse(image, kernel):
    shapes = ellipse_rectangles(kernel)
    dilated = None
    for kh, kw in shapes:
        layer = morph_rect(image, kh, kw, True)
        dilated = layer if dilated is None else np.maximum(dilated, layer, out=dilated)
    closed = None
    for kh, kw in shapes:
        layer = morph_rect(dilated, kh, kw, False)
        closed = layer if closed is None else np.minimum(closed, layer, out=closed)
    return closed


def area_resize(image, height, width):
    if image.ndim == 2:
        return resize_2d(image, height, width, area=True)
    return np.stack([resize_2d(image[..., c], height, width, area=True) for c in range(image.shape[2])], axis=-1)


def illumination_gain(image, inside, grid=14, smoothness=0.03, degree=4, chroma_degree=2, strength=1.0, max_gain=2.2,
                      close_frac=0.02, max_tint=0.12, work_side=128, correct_colour=True, detail_side=768,
                      min_paper_share_for_local_cast=0.3, max_local_cast=0.06):
    h, w = image.shape[:2]
    detail_scale = min(1.0, detail_side / max(h, w))
    detail_h, detail_w = max(16, int(round(h * detail_scale))), max(16, int(round(w * detail_scale)))
    detail = area_resize(image, detail_h, detail_w)
    kernel_side = max(3, int(round(close_frac * max(detail_h, detail_w))) | 1)
    kernel = ellipse_kernel(kernel_side)
    detail_closed = close_ellipse(detail, kernel)
    scale = work_side / max(h, w)
    small_h, small_w = max(16, int(round(h * scale))), max(16, int(round(w * scale)))
    closed = area_resize(detail_closed, small_h, small_w)
    small_inside = area_resize(inside.astype(np.float32), small_h, small_w) > 0.99
    luminance = closed.mean(axis=2)
    log_closed = np.log(np.clip(closed, 0.02, 1.0))
    log_tint = log_closed - log_closed.mean(axis=2, keepdims=True)
    bright = small_inside & (luminance >= np.percentile(luminance[small_inside], 60)) if small_inside.any() else small_inside
    paper_tint = np.median(log_tint[bright], axis=0) if bright.any() else np.zeros(3, np.float32)
    paper = small_inside & (np.abs(log_tint - paper_tint).max(axis=2) < max_tint) & (luminance > 0.08)
    if paper.sum() < 0.05 * paper.size:
        return None
    log_luminance = np.log(np.clip(luminance, 0.02, 1.0)).ravel()
    if grid:
        fitted = robust_grid_surface(log_luminance, paper.ravel(), bilinear_grid_matrix(small_h, small_w, grid),
                                     grid_laplacian(grid), smoothness)
        if fitted is None:
            return None
        log_illumination = fitted.reshape(small_h, small_w)
    else:
        basis = polynomial_basis(small_h, small_w, degree)
        coefficients = robust_surface(log_luminance, paper.ravel(), basis)
        if coefficients is None:
            return None
        log_illumination = (basis @ coefficients).reshape(small_h, small_w)
    reference = np.percentile(log_illumination[small_inside], 95)
    log_gain = np.clip(reference - log_illumination, 0.0, np.log(max_gain)) * strength
    gains = [log_gain] * 3
    if correct_colour:
        chroma_basis = polynomial_basis(small_h, small_w, chroma_degree)
        log_gray = log_closed.mean(axis=2)
        paper_share = paper.sum() / max(small_inside.sum(), 1)
        gains = []
        for channel in range(3):
            ratio = log_closed[..., channel] - log_gray
            global_cast = float(np.median(ratio[paper]))
            cast = np.full_like(log_gain, global_cast)
            if paper_share >= min_paper_share_for_local_cast:
                coefficients = robust_surface(ratio.ravel(), paper.ravel(), chroma_basis, dark_tolerance=1.0)
                if coefficients is not None:
                    local = (chroma_basis @ coefficients).reshape(small_h, small_w)
                    cast = global_cast + np.clip(local - global_cast, -max_local_cast, max_local_cast)
            gains.append(log_gain - cast * strength)
    gain = resize_field(np.exp(np.stack(gains)).astype(np.float32), h, w, cubic=True)
    return np.clip(gain, 0.5, max_gain * 1.3).transpose(1, 2, 0)


def correct_illumination(image, inside, **options):
    gain = illumination_gain(image, inside, **options)
    if gain is None:
        return image
    corrected = np.clip(image * gain, 0.0, 1.0)
    corrected[~inside] = 1.0
    return corrected


def masked_channels(image, inside):
    flat = inside.ravel()
    return [np.compress(flat, image[..., channel].ravel()) for channel in range(image.shape[2])]


def white_balance(image, inside, percentile=0.9, max_gain=1.35):
    if int(inside.sum()) < 100:
        return image
    bright = np.array([quantiles(channel, [percentile])[0] for channel in masked_channels(image, inside)], np.float32)
    target = min(float(bright.max()), 1.0)
    gain = np.clip(np.float32(target) / np.maximum(bright, np.float32(1e-3)), 1.0, max_gain).astype(np.float32)
    balanced = np.clip(image * gain, 0.0, 1.0)
    balanced[~inside] = 1.0
    return balanced


def ink_levels(image, inside, low_percentile=0.01, high_percentile=0.9, low_target=0.06, high_target=0.97):
    if int(inside.sum()) < 100:
        return image
    red, green, blue = masked_channels(image, inside)
    gray = (red + green + blue) / np.float32(3)
    low, high = (np.float32(value) for value in quantiles(gray, [low_percentile, high_percentile]))
    if float(high - low) < 0.15:
        return image
    scale = np.float32((high_target - low_target) / (high - low))
    leveled = np.clip((image - low) * scale + np.float32(low_target), 0.0, 1.0)
    leveled[~inside] = 1.0
    return leveled


def trim_bounds(inside, max_outside):
    height, width = inside.shape
    integral = np.pad(inside.astype(np.int64).cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))

    def count(y0, y1, x0, x1):
        return int(integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0])

    top, bottom, left, right = 0, height, 0, width
    for _ in range(height + width):
        if bottom <= top or right <= left:
            break
        span_w, span_h = right - left, bottom - top
        candidates = {
            "top": 1.0 - count(top, top + 1, left, right) / span_w,
            "bottom": 1.0 - count(bottom - 1, bottom, left, right) / span_w,
            "left": 1.0 - count(top, bottom, left, left + 1) / span_h,
            "right": 1.0 - count(top, bottom, right - 1, right) / span_h,
        }
        side, worst = max(candidates.items(), key=lambda item: item[1])
        if worst <= max_outside or bottom - top < height * 0.6 or right - left < width * 0.6:
            break
        if side == "top":
            top += 1
        elif side == "bottom":
            bottom -= 1
        elif side == "left":
            left += 1
        else:
            right -= 1
    return top, bottom, left, right


def trim_outside(image, inside, max_outside):
    top, bottom, left, right = trim_bounds(inside, max_outside)
    return image[top:bottom, left:right], inside[top:bottom, left:right]


def correct(image, inside=None, illumination=True, balance=True, levels=True, trim=None, **options):
    if image.dtype == np.uint8:
        image = to_unit(image)
    image = image.astype(np.float32, copy=True)
    inside = np.ones(image.shape[:2], bool) if inside is None else inside
    if illumination:
        image = correct_illumination(image, inside, **options)
    if balance:
        image = white_balance(image, inside)
    if levels:
        image = ink_levels(image, inside)
    if trim:
        image, inside = trim_outside(image, inside, trim)
    return image
