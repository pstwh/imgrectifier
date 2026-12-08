import cv2
import numpy as np


def binarize(gray):
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def glyphs(binary):
    height = binary.shape[0]
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    x, y, w, h, area = (stats[1:, column] for column in range(5))
    keep = (max(2.0, height / 400) <= h) & (h <= height / 18) & ~(w > 12 * h) & ~(area < 0.15 * w * h)
    boxes = np.column_stack([x, y, w, h, centroids[1:, 0], centroids[1:, 1]])[keep]
    return boxes.astype(np.float32).reshape(-1, 6)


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

