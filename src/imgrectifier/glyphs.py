import numpy as np

from .imaging import _native


def _binarize_numpy(gray, radius=15, c_offset=15.0):
    h, w = gray.shape
    integ = np.pad(gray.astype(np.int64).cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    ys = np.arange(h)
    xs = np.arange(w)
    y0 = np.maximum(ys - radius, 0)
    y1 = np.minimum(ys + radius + 1, h)
    x0 = np.maximum(xs - radius, 0)
    x1 = np.minimum(xs + radius + 1, w)
    sums = integ[y1[:, None], x1[None, :]] - integ[y0[:, None], x1[None, :]] - integ[y1[:, None], x0[None, :]] + integ[y0[:, None], x0[None, :]]
    counts = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    raw = (gray.astype(np.float64) < (sums / counts) - c_offset)
    p1 = np.pad(raw, ((0, 1), (0, 1)), mode="edge")
    eroded = p1[:h, :w] & p1[:h, 1:w + 1] & p1[1:h + 1, :w] & p1[1:h + 1, 1:w + 1]
    p2 = np.pad(eroded, ((1, 0), (1, 0)), mode="edge")
    opened = p2[1:h + 1, 1:w + 1] | p2[1:h + 1, :w] | p2[:h, 1:w + 1] | p2[:h, :w]
    return np.where(opened, np.uint8(255), np.uint8(0))


def binarize(gray):
    gray = np.ascontiguousarray(gray, dtype=np.uint8)
    if _native is not None:
        out = np.empty_like(gray)
        _native.binarize_open(gray, out, 15, 15.0)
        return out
    return _binarize_numpy(gray)


def _glyphs_numpy(binary, min_h, max_h):
    h, w = binary.shape
    fg = binary > 0
    labels = np.zeros((h, w), dtype=np.int32)
    parent = [0]
    next_lbl = 1

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra < rb:
            parent[rb] = ra
            return ra
        if rb < ra:
            parent[ra] = rb
            return rb
        return ra

    ys_fg, xs_fg = np.nonzero(fg)
    for y, x in zip(ys_fg.tolist(), xs_fg.tolist()):
        root = 0
        if x > 0 and labels[y, x - 1]:
            root = int(labels[y, x - 1])
        if y > 0:
            if x > 0 and labels[y - 1, x - 1]:
                nb = int(labels[y - 1, x - 1])
                root = union(root, nb) if root else nb
            if labels[y - 1, x]:
                nb = int(labels[y - 1, x])
                root = union(root, nb) if root else nb
            if x + 1 < w and labels[y - 1, x + 1]:
                nb = int(labels[y - 1, x + 1])
                root = union(root, nb) if root else nb
        if not root:
            root = next_lbl
            parent.append(root)
            next_lbl += 1
        labels[y, x] = root

    if next_lbl == 1:
        return np.empty((0, 6), dtype=np.float32)
    roots = np.array([find(i) for i in range(next_lbl)], dtype=np.int32)
    lbl_fg = roots[labels[ys_fg, xs_fg]]
    uniq, inv = np.unique(lbl_fg, return_inverse=True)
    n_c = len(uniq)
    area = np.bincount(inv, minlength=n_c)
    min_x = np.full(n_c, w, dtype=np.int32)
    max_x = np.zeros(n_c, dtype=np.int32)
    min_y = np.full(n_c, h, dtype=np.int32)
    max_y = np.zeros(n_c, dtype=np.int32)
    np.minimum.at(min_x, inv, xs_fg)
    np.maximum.at(max_x, inv, xs_fg)
    np.minimum.at(min_y, inv, ys_fg)
    np.maximum.at(max_y, inv, ys_fg)
    sum_x = np.bincount(inv, weights=xs_fg.astype(np.float64), minlength=n_c)
    sum_y = np.bincount(inv, weights=ys_fg.astype(np.float64), minlength=n_c)
    bw = max_x - min_x + 1
    bh = max_y - min_y + 1
    keep = (min_h <= bh) & (bh <= max_h) & ~(bw > 12 * bh) & ~(area < 0.15 * bw * bh)
    if not keep.any():
        return np.empty((0, 6), dtype=np.float32)
    cx = sum_x[keep] / area[keep]
    cy = sum_y[keep] / area[keep]
    return np.column_stack([min_x[keep], min_y[keep], bw[keep], bh[keep], cx, cy]).astype(np.float32)


def glyphs(binary):
    height = binary.shape[0]
    min_h = max(2.0, height / 400.0)
    max_h = height / 18.0
    if _native is not None:
        raw = _native.connected_glyphs(np.ascontiguousarray(binary, dtype=np.uint8), float(min_h), float(max_h))
        if not raw:
            return np.empty((0, 6), dtype=np.float32)
        return np.frombuffer(raw, dtype=np.float32).reshape(-1, 6).copy()
    return _glyphs_numpy(binary, min_h, max_h)


def scalar_searchsorted(array, keys, side):
    base = np.zeros(len(keys), np.int64)
    remaining = len(array)
    if remaining == 0:
        return base
    while remaining > 1:
        half = remaining // 2
        probe = array[base + half]
        go_right = (probe < keys) if side == "left" else (probe <= keys)
        base = np.where(go_right, base + half, base)
        remaining -= half
    last = array[base]
    return base + ((last < keys) if side == "left" else (last <= keys))


def best_neighbours(lefts, rights, centers_y, heights, chunk=2048):
    count = len(lefts)
    starts = scalar_searchsorted(lefts, rights - 0.3 * heights, "left")
    stops = scalar_searchsorted(lefts, rights + 1.2 * heights + 2.0, "right")
    choices = np.full(count, -1)
    costs = np.full(count, np.inf)
    for first in range(0, count, chunk):
        rows = np.arange(first, min(count, first + chunk))
        width = int(max(1, (stops[rows] - starts[rows]).max()))
        candidates = starts[rows, None] + np.arange(width)[None, :]
        in_range = (candidates < stops[rows, None]) & (candidates != rows[:, None])
        candidates = np.minimum(candidates, count - 1)
        own_heights = heights[rows, None]
        size_ratio = heights[candidates] / own_heights
        vertical = np.abs(centers_y[candidates] - centers_y[rows, None]) / np.maximum(np.maximum(heights[candidates], own_heights), 4.0)
        valid = in_range & (vertical < 0.35) & (size_ratio > 0.55) & (size_ratio < 1.8) & (lefts[candidates] > lefts[rows, None])
        cost = (lefts[candidates] - rights[rows, None]).clip(min=0) / own_heights + 2.0 * vertical
        cost = np.where(valid, cost, np.inf)
        position = np.argmin(cost, axis=1)
        has_valid = valid.any(axis=1)
        choices[rows[has_valid]] = candidates[has_valid, position[has_valid]]
        costs[rows[has_valid]] = cost[has_valid, position[has_valid]]
    return choices, costs


def text_lines(binary, glyph_boxes, min_glyphs=5):
    if len(glyph_boxes) == 0:
        return []
    order = np.argsort(glyph_boxes[:, 4])
    boxes = glyph_boxes[order]
    lefts, rights = boxes[:, 0], boxes[:, 0] + boxes[:, 2]
    centers_y, heights = boxes[:, 5], boxes[:, 3]
    count = len(boxes)
    choices, costs = best_neighbours(lefts, rights, centers_y, heights)
    best_right = np.full(count, -1)
    chosen = np.where(choices >= 0)[0]
    if len(chosen):
        order_by_target = np.lexsort((chosen, costs[chosen], choices[chosen]))
        ranked = chosen[order_by_target]
        first_of_target = np.ones(len(ranked), bool)
        first_of_target[1:] = choices[ranked[1:]] != choices[ranked[:-1]]
        winners = ranked[first_of_target]
        best_right[winners] = choices[winners]
    has_left = np.zeros(count, bool)
    has_left[best_right[best_right >= 0]] = True
    lines = []
    for head in np.where(~has_left)[0]:
        chain = [head]
        while best_right[chain[-1]] >= 0 and len(chain) < count:
            chain.append(best_right[chain[-1]])
        if len(chain) >= min_glyphs:
            lines.append(boxes[chain])
    return lines
