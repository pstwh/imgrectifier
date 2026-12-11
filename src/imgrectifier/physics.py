import numpy as np

from .blur import gaussian_blur, sobel_xy
from .glyphs import binarize, glyphs
from .imaging import _native, remap_2d, resize_2d, resize_rgb, rgb_to_gray, warp

_grid_cache = {}
_identity_cache = {}


def aligned_grid(size, source):
    key = (int(size), int(source))
    cached = _grid_cache.get(key)
    if cached is None:
        axis = np.arange(size, dtype=np.float32) * np.float32((source - 1) / max(size - 1, 1))
        cached = tuple(np.ascontiguousarray(arr) for arr in np.meshgrid(axis, axis))
        _grid_cache[key] = cached
    return cached


def identity_flow(size=448):
    key = int(size)
    cached = _identity_cache.get(key)
    if cached is None:
        u = np.linspace(0.0, 1.0, size, dtype=np.float32)
        gx, gy = np.meshgrid(u, u)
        cached = np.ascontiguousarray(np.stack([gx, gy], axis=0))
        _identity_cache[key] = cached
    return cached.copy()


def extrapolate(flow, pad):
    if pad <= 0:
        return flow
    left = flow[..., :1] + (flow[..., :1] - flow[..., 8:9]) / np.float32(8.0) * np.arange(pad, 0, -1, dtype=np.float32)
    right = flow[..., -1:] + (flow[..., -1:] - flow[..., -9:-8]) / np.float32(8.0) * np.arange(1, pad + 1, dtype=np.float32)
    flow = np.concatenate([left, flow, right], axis=-1)
    steps = np.arange(pad, 0, -1, dtype=np.float32)[:, None]
    top = flow[..., :1, :] + (flow[..., :1, :] - flow[..., 8:9, :]) / np.float32(8.0) * steps
    bottom = flow[..., -1:, :] + (flow[..., -1:, :] - flow[..., -9:-8, :]) / np.float32(8.0) * steps[::-1]
    return np.concatenate([top, flow, bottom], axis=-2)


def sample_channels(field, map_x, map_y):
    return np.stack([remap_2d(c, map_x, map_y) for c in field])


def sample_field(field, pts_hw2):
    h, w = field.shape[:2]
    mx = np.clip(pts_hw2[..., 0] * (w - 1), 0, w - 1).astype(np.float32)
    my = np.clip(pts_hw2[..., 1] * (h - 1), 0, h - 1).astype(np.float32)
    if field.ndim == 2:
        return remap_2d(field, mx, my)
    return np.stack([remap_2d(field[..., c], mx, my) for c in range(field.shape[2])], axis=-1)


def _erode_3x3(mask_bool):
    h, w = mask_bool.shape
    p = np.pad(mask_bool, 1, mode="edge")
    return (
        p[:h, :w] & p[:h, 1:w + 1] & p[:h, 2:w + 2]
        & p[1:h + 1, :w] & p[1:h + 1, 1:w + 1] & p[1:h + 1, 2:w + 2]
        & p[2:h + 2, :w] & p[2:h + 2, 1:w + 1] & p[2:h + 2, 2:w + 2]
    )


def _edt_1d_numpy(f):
    n = len(f)
    inf = 1e20
    v = np.zeros(n, dtype=np.int32)
    z = np.empty(n + 1, dtype=np.float64)
    k = -1
    for q in range(n):
        fq = float(f[q])
        if fq >= inf * 0.5:
            continue
        s = -inf
        while k >= 0:
            vk = int(v[k])
            s = ((fq + q * q) - (float(f[vk]) + vk * vk)) / (2.0 * (q - vk))
            if s <= z[k]:
                k -= 1
            else:
                break
        k += 1
        v[k] = q
        z[k] = -inf if k == 0 else s
        z[k + 1] = inf
    out_d = np.full(n, inf, dtype=np.float64)
    out_q = np.zeros(n, dtype=np.int32)
    if k < 0:
        return out_d, out_q
    j = 0
    for p in range(n):
        while z[j + 1] < p:
            j += 1
        q = int(v[j])
        diff = p - q
        out_d[p] = diff * diff + float(f[q])
        out_q[p] = q
    return out_d, out_q


def _edt_nearest_numpy(target_u8):
    h, w = target_u8.shape
    inf = 1e20
    row_d = np.empty((h, w), dtype=np.float64)
    row_nx = np.empty((h, w), dtype=np.int32)
    for y in range(h):
        f = np.where(target_u8[y] > 0, 0.0, inf)
        row_d[y], row_nx[y] = _edt_1d_numpy(f)
    dist = np.empty((h, w), dtype=np.float32)
    ny_idx = np.empty((h, w), dtype=np.int32)
    nx_idx = np.empty((h, w), dtype=np.int32)
    for x in range(w):
        cd, cny = _edt_1d_numpy(row_d[:, x])
        dist[:, x] = np.sqrt(cd).astype(np.float32)
        ny_idx[:, x] = cny
        nx_idx[:, x] = row_nx[cny, x]
    return dist, ny_idx, nx_idx


def edt_nearest(target_u8):
    target_u8 = np.ascontiguousarray(target_u8, dtype=np.uint8)
    h, w = target_u8.shape
    if _native is not None:
        dist = np.empty((h, w), np.float32)
        ny_idx = np.empty((h, w), np.int32)
        nx_idx = np.empty((h, w), np.int32)
        _native.edt_nearest(target_u8, dist, ny_idx, nx_idx)
        return dist, ny_idx, nx_idx
    return _edt_nearest_numpy(target_u8)


def boundary_nearest_map(paper_mask):
    m = paper_mask > 0.5
    er = _erode_3x3(m)
    contour = m & (~er)
    if int(contour.sum()) < 20:
        return None, None
    h, w = m.shape
    dist, ny_idx, nx_idx = edt_nearest(contour.astype(np.uint8))
    nx = nx_idx.astype(np.float32) / max(w - 1, 1)
    ny = ny_idx.astype(np.float32) / max(h - 1, 1)
    dist_norm = dist.astype(np.float32) / max(h - 1, w - 1, 1)
    return np.stack([nx, ny], axis=-1), dist_norm


def compute_contour_curvature_map(paper_mask):
    m = (paper_mask > 0.5).astype(np.uint8)
    dist_in = edt_nearest(1 - m)[0]
    dist_out = edt_nearest(m)[0]
    sdf = gaussian_blur(dist_in - dist_out, 5, 1.0)
    gx, gy = sobel_xy(sdf)
    gx = gx * np.float32(0.125)
    gy = gy * np.float32(0.125)
    mag = np.sqrt(gx * gx + gy * gy + np.float32(1e-6))
    nx = gx / mag
    ny = gy / mag
    dnx_x, _ = sobel_xy(nx)
    _, dny_y = sobel_xy(ny)
    kappa = np.abs(dnx_x * np.float32(0.125) + dny_y * np.float32(0.125))
    near_edge = (np.abs(sdf) <= 4.0).astype(np.float32)
    return gaussian_blur(np.clip(kappa * near_edge * np.float32(6.0), 0.0, 1.0), 5, 1.2).astype(np.float32)


def estimate_glyph_orientation(rect_img, grid=33):
    gray = rect_img if rect_img.ndim == 2 else rgb_to_gray(rect_img)
    h, w = gray.shape
    binary = binarize(gray)
    gboxes = glyphs(binary)
    ori_c = np.zeros((grid, grid), np.float32)
    ori_s = np.zeros((grid, grid), np.float32)
    ori_w = np.zeros((grid, grid), np.float32)

    n_g = len(gboxes)
    if n_g >= 10:
        if n_g > 900:
            step_k = max(1, n_g // 900)
            gboxes = gboxes[::step_k]
            n_g = len(gboxes)
        order = np.argsort(gboxes[:, 4])
        gboxes = gboxes[order]
        cx = gboxes[:, 4].astype(np.float32)
        cy = (gboxes[:, 1] + np.float32(0.5) * gboxes[:, 3]).astype(np.float32)
        gh = np.maximum(gboxes[:, 3].astype(np.float32), np.float32(4.0))
        stops = np.searchsorted(cx, cx + gh * np.float32(4.5), side="right")
        starts = np.arange(1, n_g + 1, dtype=np.int64)
        span = int(max(1, (stops - starts).max()))
        if span > 0:
            cand = starts[:, None] + np.arange(span, dtype=np.int64)[None, :]
            in_range = cand < stops[:, None]
            cand = np.minimum(cand, n_g - 1)
            dx = cx[cand] - cx[:, None]
            dy = cy[cand] - cy[:, None]
            dist = np.hypot(dx, dy)
            same_h = np.abs(gh[cand] - gh[:, None]) < np.float32(0.65) * gh[:, None]
            valid = in_range & (dx > 0.0) & (dist > gh[:, None] * np.float32(0.4)) & (dist < gh[:, None] * np.float32(4.5)) & same_h
            dist_masked = np.where(valid, dist, np.float32(1e9))
            k_nbr = min(3, span)
            if span > k_nbr:
                top_k = np.argpartition(dist_masked, k_nbr - 1, axis=1)[:, :k_nbr]
                row_idx = np.arange(n_g)[:, None]
                sel_valid = valid[row_idx, top_k]
                sel_dx = dx[row_idx, top_k][sel_valid]
                sel_dy = dy[row_idx, top_k][sel_valid]
                sel_dist = dist[row_idx, top_k][sel_valid]
                sel_i = np.broadcast_to(row_idx, top_k.shape)[sel_valid]
                sel_j = cand[row_idx, top_k][sel_valid]
            else:
                row_idx = np.arange(n_g)[:, None]
                sel_valid = valid
                sel_dx = dx[sel_valid]
                sel_dy = dy[sel_valid]
                sel_dist = dist[sel_valid]
                sel_i = np.broadcast_to(row_idx, cand.shape)[sel_valid]
                sel_j = cand[sel_valid]
            ang = np.arctan2(sel_dy, sel_dx)
            ok_a = np.abs(ang) <= np.radians(48.0)
            if ok_a.any():
                ang = ang[ok_a]
                sel_i = sel_i[ok_a]
                sel_j = sel_j[ok_a]
                sel_dist = sel_dist[ok_a]
                gx = np.clip((0.5 * (cx[sel_i] + cx[sel_j]) / w * grid).astype(np.int32), 0, grid - 1)
                gy = np.clip((0.5 * (cy[sel_i] + cy[sel_j]) / h * grid).astype(np.int32), 0, grid - 1)
                wgt = (1.0 / (1.0 + sel_dist / np.maximum(gh[sel_i], 1.0))).astype(np.float32)
                np.add.at(ori_c, (gy, gx), wgt * np.cos(2.0 * ang))
                np.add.at(ori_s, (gy, gx), wgt * np.sin(2.0 * ang))
                np.add.at(ori_w, (gy, gx), wgt)

    ori_c = gaussian_blur(ori_c, 5, 1.2)
    ori_s = gaussian_blur(ori_s, 5, 1.2)
    ori_w = gaussian_blur(ori_w, 5, 1.2)
    mag = np.hypot(ori_c, ori_s)
    coh = np.clip(mag / np.maximum(ori_w, 1e-4), 0.0, 1.0)
    conf = np.clip(ori_w / 1.5, 0.0, 1.0) * (coh ** 2)
    c_norm = ori_c / np.maximum(mag, 1e-6)
    s_norm = ori_s / np.maximum(mag, 1e-6)
    orient = np.stack([c_norm, s_norm], axis=-1)
    ang_map = 0.5 * np.arctan2(s_norm, c_norm)
    gx_a, gy_a = sobel_xy(ang_map)
    crease = np.clip(np.hypot(gx_a, gy_a) * 2.5, 0.0, 1.0)
    return orient, conf, crease


def fuse_phys_with_glyphs(image_rgb, flow_2hw, phys_dict, margin=0.12, glyph_weight=0.85, conf_thresh=0.50):
    gray640 = warp(image_rgb, flow_2hw, 640, 640, gray=True)[0]
    ori_g, conf_g, cr_g = estimate_glyph_orientation(gray640, grid=33)

    size = flow_2hw.shape[-1]
    pad = int(round(margin * (size - 1)))
    full = size + 2 * pad
    p0 = pad / (full - 1.0)
    p1 = (pad + size - 1.0) / (full - 1.0)

    oh, ow = phys_dict["orient"].shape[:2]
    x0 = int(round(p0 * (ow - 1)))
    x1 = int(round(p1 * (ow - 1))) + 1
    y0 = int(round(p0 * (oh - 1)))
    y1 = int(round(p1 * (oh - 1))) + 1
    iw, ih = max(2, x1 - x0), max(2, y1 - y0)

    ori_full = np.zeros((oh, ow, 2), np.float32)
    ori_full[..., 0] = 1.0
    conf_full = np.zeros((oh, ow), np.float32)
    cr_full = np.zeros((oh, ow), np.float32)
    ori_full[y0:y1, x0:x1, 0] = resize_2d(ori_g[..., 0], ih, iw, area=False)
    ori_full[y0:y1, x0:x1, 1] = resize_2d(ori_g[..., 1], ih, iw, area=False)
    conf_full[y0:y1, x0:x1] = resize_2d(conf_g, ih, iw, area=False)
    cr_full[y0:y1, x0:x1] = resize_2d(cr_g, ih, iw, area=False)

    paper_m = phys_dict["paper_prob"]
    occ_m = phys_dict["occ_prob"]
    if paper_m.shape != (oh, ow):
        paper_m = resize_2d(paper_m, oh, ow, area=True)
        occ_m = resize_2d(occ_m, oh, ow, area=True)
    gate = (paper_m > 0.65) & (occ_m < 0.25) & (conf_full >= conf_thresh)

    out = dict(phys_dict)
    tilt_deg = np.abs(0.5 * np.arctan2(ori_full[..., 1], ori_full[..., 0])) * (180.0 / np.pi)
    out["tilt_boost"] = np.where(gate & (tilt_deg > 6.0), np.clip((tilt_deg - 6.0) / 14.0, 0.0, 1.0) * conf_full, 0.0).astype(np.float32)
    if not gate.any():
        return out

    w_g = np.where(gate, glyph_weight * conf_full, 0.0).astype(np.float32)
    w_n = np.maximum(phys_dict["orient_conf"], 0.15) * np.where(gate & (tilt_deg > 8.0), 0.35, 1.0)
    blend_c = w_n * phys_dict["orient"][..., 0] + w_g * ori_full[..., 0]
    blend_s = w_n * phys_dict["orient"][..., 1] + w_g * ori_full[..., 1]
    mag = np.hypot(blend_c, blend_s)
    out["orient"] = np.where(
        gate[..., None] & (mag[..., None] > 1e-4),
        np.stack([blend_c / np.maximum(mag, 1e-6), blend_s / np.maximum(mag, 1e-6)], axis=-1),
        phys_dict["orient"],
    ).astype(np.float32)
    out["orient_conf"] = np.maximum(
        phys_dict["orient_conf"],
        np.where(gate, conf_full * paper_m * (1.0 - occ_m), 0.0),
    ).astype(np.float32)
    out["crease"] = np.maximum(phys_dict["crease"], np.where(gate, cr_full * 0.70, 0.0)).astype(np.float32)
    return out


def _solve_banded_numpy(band, rhs):
    n, stride = band.shape
    bw = stride - 1
    for j in range(n):
        diag = band[j, 0]
        if diag <= 1e-15:
            diag = 1e-15
        ljj = float(np.sqrt(diag))
        band[j, 0] = ljj
        m = min(bw, n - 1 - j)
        if m <= 0:
            continue
        col = band[j, 1:m + 1]
        col /= ljj
        for k in range(1, m + 1):
            ljk = col[k - 1]
            if ljk != 0.0:
                length = m - k + 1
                band[j + k, :length] -= ljk * col[k - 1:m]
    for j in range(n):
        yj = rhs[j] / band[j, 0]
        rhs[j] = yj
        m = min(bw, n - 1 - j)
        if m > 0:
            rhs[j + 1:j + 1 + m] -= band[j, 1:m + 1] * yj
    for j in range(n - 1, -1, -1):
        m = min(bw, n - 1 - j)
        val = rhs[j]
        if m > 0:
            val -= float(np.dot(band[j, 1:m + 1], rhs[j + 1:j + 1 + m]))
        rhs[j] = val / band[j, 0]
    return rhs


def _accumulate_banded_numpy(band, rhs, cols, vals, beq, weights):
    k = cols.shape[1]
    for a in range(k):
        ca = cols[:, a]
        wva = weights * vals[:, a]
        np.add.at(rhs, ca, wva * beq)
        np.add.at(band, (ca, 0), wva * vals[:, a])
        for b in range(a + 1, k):
            cb = cols[:, b]
            lo = np.minimum(ca, cb)
            hi = np.maximum(ca, cb)
            diff = hi - lo
            contrib = wva * vals[:, b]
            same = diff == 0
            if same.any():
                np.add.at(band, (lo[same], 0), 2.0 * contrib[same])
            other = ~same
            if other.any():
                np.add.at(band, (lo[other], diff[other]), contrib[other])


def solve_physics(
    flow_2hw,
    phys_dict,
    margin=0.12,
    grid=29,
    iters=3,
    w_anchor=0.8,
    w_smooth=8.0,
    w_boundary=220.0,
    w_boundary_far=6000.0,
    boundary_deadzone=0.010,
    w_orient=22.0,
    w_orient_v=10.0,
    w_isometry=15.0,
    max_boundary_snap=0.16,
    use_boundary=True,
    use_orient=True,
    use_orient_v=True,
    use_isometry=True,
):
    size = flow_2hw.shape[-1]
    pad = int(round(margin * (size - 1)))
    full = size + 2 * pad
    p0 = pad / (full - 1.0)
    p1 = (pad + size - 1.0) / (full - 1.0)
    span = p1 - p0

    u = np.linspace(p0, p1, grid, dtype=np.float32)
    U, V = np.meshgrid(u, u)
    Q = np.stack([U, V], axis=-1)
    init_Q = Q.copy()
    n = grid * grid
    num_vars = 2 * n
    bw = 4 * grid
    scale = float(grid - 1) / max(span, 1e-4)

    paper_prob = phys_dict["paper_prob"].copy()
    occ_prob = phys_dict["occ_prob"]
    orient = phys_dict["orient"]
    orient_v = phys_dict.get("orient_v")
    orient_conf = phys_dict["orient_conf"]
    log_stretch = phys_dict["log_stretch"]
    crease = phys_dict["crease"]
    tilt_boost = phys_dict.get("tilt_boost")

    padded = extrapolate(flow_2hw.astype(np.float32), pad)
    ph = paper_prob.shape[0]
    gx_p, gy_p = aligned_grid(ph, full)
    vf_s = sample_channels(padded, gx_p, gy_p)
    in_photo = (vf_s[0] >= -0.002) & (vf_s[0] <= 1.002) & (vf_s[1] >= -0.002) & (vf_s[1] <= 1.002)
    paper_prob = paper_prob * in_photo.astype(np.float32)

    near_xy, dist_map = boundary_nearest_map(paper_prob) if use_boundary else (None, None)
    sil_curv = compute_contour_curvature_map(paper_prob) if near_xy is not None else None

    rr, cc = np.meshgrid(np.arange(grid, dtype=np.int32), np.arange(grid, dtype=np.int32), indexing="ij")
    vid_x = (rr * grid + cc) * 2
    vid_y = vid_x + 1
    is_border = (rr == 0) | (rr == grid - 1) | (cc == 0) | (cc == grid - 1)
    is_corner = ((rr == 0) | (rr == grid - 1)) & ((cc == 0) | (cc == grid - 1))

    ones_n = np.ones((n, 1), dtype=np.float64)
    sx_cols_x = np.ascontiguousarray(np.stack([vid_x[:, :-2].ravel(), vid_x[:, 1:-1].ravel(), vid_x[:, 2:].ravel()], axis=1), np.int32)
    sx_cols_y = np.ascontiguousarray(np.stack([vid_y[:, :-2].ravel(), vid_y[:, 1:-1].ravel(), vid_y[:, 2:].ravel()], axis=1), np.int32)
    sy_cols_x = np.ascontiguousarray(np.stack([vid_x[:-2, :].ravel(), vid_x[1:-1, :].ravel(), vid_x[2:, :].ravel()], axis=1), np.int32)
    sy_cols_y = np.ascontiguousarray(np.stack([vid_y[:-2, :].ravel(), vid_y[1:-1, :].ravel(), vid_y[2:, :].ravel()], axis=1), np.int32)
    s_vals = np.broadcast_to(np.array([1.0, -2.0, 1.0], dtype=np.float64), (grid * (grid - 2), 3)).copy()
    s_zeros = np.zeros(grid * (grid - 2), dtype=np.float64)

    ix_cols_x = np.ascontiguousarray(np.stack([vid_x[:, 1:].ravel(), vid_x[:, :-1].ravel()], axis=1), np.int32)
    ix_cols_y = np.ascontiguousarray(np.stack([vid_y[:, 1:].ravel(), vid_y[:, :-1].ravel()], axis=1), np.int32)
    iy_cols_x = np.ascontiguousarray(np.stack([vid_x[1:, :].ravel(), vid_x[:-1, :].ravel()], axis=1), np.int32)
    iy_cols_y = np.ascontiguousarray(np.stack([vid_y[1:, :].ravel(), vid_y[:-1, :].ravel()], axis=1), np.int32)
    iso_vals = np.broadcast_to(np.array([1.0, -1.0], dtype=np.float64), (grid * (grid - 1), 2)).copy()

    ax_cols = np.ascontiguousarray(vid_x.ravel()[:, None], np.int32)
    ay_cols = np.ascontiguousarray(vid_y.ravel()[:, None], np.int32)
    init_x = np.ascontiguousarray(init_Q[..., 0].ravel(), np.float64)
    init_y = np.ascontiguousarray(init_Q[..., 1].ravel(), np.float64)

    band = np.empty((num_vars, bw + 1), dtype=np.float64)
    rhs = np.empty(num_vars, dtype=np.float64)
    accum = _native.accumulate_banded if _native is not None else _accumulate_banded_numpy

    for _ in range(iters):
        band.fill(0.0)
        rhs.fill(0.0)

        occ_v = sample_field(occ_prob, Q)
        ori_q = sample_field(orient, Q)
        oriv_q = sample_field(orient_v, Q) if orient_v is not None else None
        ocf_q = sample_field(orient_conf, Q)
        ls_q = sample_field(log_stretch, Q)
        cr_q = sample_field(crease, Q)
        tb_q = sample_field(tilt_boost, Q) if tilt_boost is not None else np.zeros((grid, grid), np.float32)
        cr_w = np.exp(-3.5 * np.clip(cr_q, 0.0, 1.0))

        wa = np.full((grid, grid), w_anchor, np.float32)
        if near_xy is not None:
            wa = np.where(is_border & (occ_v < 0.25), w_anchor * 0.20, wa)
        if use_orient or use_isometry:
            wa = np.where(~is_border, w_anchor * 0.40, wa)
        if tilt_boost is not None:
            wa = wa * np.clip(1.0 - 0.85 * tb_q, 0.12, 1.0)
        wa_f = np.maximum(wa.ravel().astype(np.float64), 1e-8)
        accum(band, rhs, ax_cols, ones_n, init_x, wa_f)
        accum(band, rhs, ay_cols, ones_n, init_y, wa_f)

        border_bend = np.zeros((grid, grid), np.float32)
        if near_xy is not None:
            near_v = sample_field(near_xy, Q)
            dist_v = sample_field(dist_map, Q)
            sil_v = sample_field(sil_curv, near_v)
            valid_b = is_border & (occ_v < 0.25) & (dist_v <= max_boundary_snap)
            if valid_b.any():
                ramp_d = np.clip((dist_v[valid_b] - boundary_deadzone) / 0.020, 0.0, 1.0)
                ramp_k = np.clip(sil_v[valid_b], 0.0, 1.0)
                ramp = np.maximum(ramp_d, 0.65 * ramp_k * (dist_v[valid_b] > boundary_deadzone * 0.5))
                border_bend[valid_b] = ramp
                wb_base = w_boundary + w_boundary_far * ramp
                wb = np.maximum(np.where(is_corner[valid_b], wb_base * 1.5, wb_base).astype(np.float64), 1e-8)
                ones_b = np.ones((len(wb), 1), dtype=np.float64)
                accum(band, rhs, np.ascontiguousarray(vid_x[valid_b][:, None], np.int32), ones_b, np.ascontiguousarray(near_v[valid_b, 0], np.float64), wb)
                accum(band, rhs, np.ascontiguousarray(vid_y[valid_b][:, None], np.int32), ones_b, np.ascontiguousarray(near_v[valid_b, 1], np.float64), wb)

        s_w = w_smooth * (scale * scale * 0.04)
        bx_relax = np.where((rr[:, 1:-1] == 0) | (rr[:, 1:-1] == grid - 1), np.clip(1.0 - 0.85 * border_bend[:, 1:-1], 0.15, 1.0), 1.0)
        by_relax = np.where((cc[1:-1, :] == 0) | (cc[1:-1, :] == grid - 1), np.clip(1.0 - 0.85 * border_bend[1:-1, :], 0.15, 1.0), 1.0)

        wx_s = np.maximum((s_w * cr_w[:, 1:-1] * bx_relax).ravel().astype(np.float64), 1e-8)
        accum(band, rhs, sx_cols_x, s_vals, s_zeros, wx_s)
        accum(band, rhs, sx_cols_y, s_vals, s_zeros, wx_s)

        wy_s = np.maximum((s_w * cr_w[1:-1, :] * by_relax).ravel().astype(np.float64), 1e-8)
        accum(band, rhs, sy_cols_x, s_vals, s_zeros, wy_s)
        accum(band, rhs, sy_cols_y, s_vals, s_zeros, wy_s)

        if use_orient:
            conf = 0.5 * (ocf_q[:, :-1] + ocf_q[:, 1:])
            mask_o = conf >= 0.15
            if mask_o.any():
                c2 = 0.5 * (ori_q[:, :-1, 0] + ori_q[:, 1:, 0])
                s2 = 0.5 * (ori_q[:, :-1, 1] + ori_q[:, 1:, 1])
                theta = 0.5 * np.arctan2(s2, c2)
                ct, st = np.cos(theta), np.sin(theta)
                nx, ny = -st[mask_o].astype(np.float64), ct[mask_o].astype(np.float64)
                tb_e = 0.5 * (tb_q[:, :-1] + tb_q[:, 1:])
                wo = np.maximum((w_orient * conf[mask_o] * (1.0 + 1.2 * tb_e[mask_o]) * scale * scale).astype(np.float64), 1e-8)
                ocols = np.ascontiguousarray(np.stack([vid_x[:, 1:][mask_o], vid_x[:, :-1][mask_o], vid_y[:, 1:][mask_o], vid_y[:, :-1][mask_o]], axis=1), np.int32)
                ovals = np.ascontiguousarray(np.stack([nx, -nx, ny, -ny], axis=1), np.float64)
                accum(band, rhs, ocols, ovals, np.zeros(len(wo), dtype=np.float64), wo)

        if use_orient_v and oriv_q is not None and w_orient_v > 0:
            conf_v = 0.5 * (ocf_q[:-1, :] + ocf_q[1:, :])
            mask_ov = conf_v >= 0.15
            if mask_ov.any():
                c2v = 0.5 * (oriv_q[:-1, :, 0] + oriv_q[1:, :, 0])
                s2v = 0.5 * (oriv_q[:-1, :, 1] + oriv_q[1:, :, 1])
                phi = 0.5 * np.arctan2(s2v, c2v)
                cp, sp_v = np.cos(phi), np.sin(phi)
                nxv, nyv = -sp_v[mask_ov].astype(np.float64), cp[mask_ov].astype(np.float64)
                wov = np.maximum((w_orient_v * conf_v[mask_ov] * scale * scale).astype(np.float64), 1e-8)
                ovcols = np.ascontiguousarray(np.stack([vid_x[1:, :][mask_ov], vid_x[:-1, :][mask_ov], vid_y[1:, :][mask_ov], vid_y[:-1, :][mask_ov]], axis=1), np.int32)
                ovvals = np.ascontiguousarray(np.stack([nxv, -nxv, nyv, -nyv], axis=1), np.float64)
                accum(band, rhs, ovcols, ovvals, np.zeros(len(wov), dtype=np.float64), wov)

        if use_isometry:
            rx = np.exp(np.clip(0.5 * (ls_q[:, :-1, 0] + ls_q[:, 1:, 0]), -0.8, 0.8))
            ry = np.exp(np.clip(0.5 * (ls_q[:-1, :, 1] + ls_q[1:, :, 1]), -0.8, 0.8))
            step_base = span / (grid - 1.0)
            row_span = (Q[:, -1, 0] - Q[:, 0, 0])[:, None]
            tgt_dx = (rx / np.maximum(rx.sum(axis=1, keepdims=True), 1e-4)) * np.maximum(row_span, step_base * 4)
            col_span = (Q[-1, :, 1] - Q[0, :, 1])[None, :]
            tgt_dy = (ry / np.maximum(ry.sum(axis=0, keepdims=True), 1e-4)) * np.maximum(col_span, step_base * 4)

            dx = Q[:, 1:, :] - Q[:, :-1, :]
            lnx = np.sqrt((dx * dx).sum(-1) + 1e-10)
            dir_x = dx / lnx[..., None]
            wix = np.maximum((w_isometry * scale * scale * np.minimum(cr_w[:, :-1], cr_w[:, 1:])).ravel().astype(np.float64), 1e-8)
            accum(band, rhs, ix_cols_x, iso_vals, np.ascontiguousarray((dir_x[..., 0] * tgt_dx).ravel(), np.float64), wix)
            accum(band, rhs, ix_cols_y, iso_vals, np.ascontiguousarray((dir_x[..., 1] * tgt_dx).ravel(), np.float64), wix)

            dy = Q[1:, :, :] - Q[:-1, :, :]
            lny = np.sqrt((dy * dy).sum(-1) + 1e-10)
            dir_y = dy / lny[..., None]
            wiy = np.maximum((w_isometry * scale * scale * np.minimum(cr_w[:-1, :], cr_w[1:, :])).ravel().astype(np.float64), 1e-8)
            accum(band, rhs, iy_cols_x, iso_vals, np.ascontiguousarray((dir_y[..., 0] * tgt_dy).ravel(), np.float64), wiy)
            accum(band, rhs, iy_cols_y, iso_vals, np.ascontiguousarray((dir_y[..., 1] * tgt_dy).ravel(), np.float64), wiy)

        if _native is not None:
            _native.solve_banded_spd(band, rhs)
        else:
            _solve_banded_numpy(band, rhs)
        new_Q = np.clip(rhs.reshape(grid, grid, 2).astype(np.float32), 0.0, 1.0)

        dxm = new_Q[:-1, 1:] - new_Q[:-1, :-1]
        dym = new_Q[1:, :-1] - new_Q[:-1, :-1]
        det = dxm[..., 0] * dym[..., 1] - dxm[..., 1] * dym[..., 0]
        step = 0.80 if float(np.percentile(det, 1)) > 0.0 else 0.30
        Q = step * new_Q + (1.0 - step) * Q

    dQ = Q - init_Q
    gx_u, gy_u = aligned_grid(size, grid)
    dQ_full = np.stack([remap_2d(dQ[..., 0], gx_u, gy_u), remap_2d(dQ[..., 1], gx_u, gy_u)], axis=-1)
    u_full = np.linspace(p0, p1, size, dtype=np.float32)
    U_full, V_full = np.meshgrid(u_full, u_full)
    q_full = np.stack([U_full, V_full], axis=-1) + dQ_full
    map_x = (q_full[..., 0] * (full - 1.0)).astype(np.float32)
    map_y = (q_full[..., 1] * (full - 1.0)).astype(np.float32)
    return sample_channels(padded, map_x, map_y).astype(np.float32)


def _rgb_to_lab_u8_scale(rgb_u8):
    rgb = rgb_u8.astype(np.float32) / np.float32(255.0)
    lin = np.where(rgb <= 0.04045, rgb / np.float32(12.92), ((rgb + np.float32(0.055)) / np.float32(1.055)) ** np.float32(2.4))
    x = (lin[..., 0] * np.float32(0.412453) + lin[..., 1] * np.float32(0.357580) + lin[..., 2] * np.float32(0.180423)) / np.float32(0.950456)
    y = lin[..., 0] * np.float32(0.212671) + lin[..., 1] * np.float32(0.715160) + lin[..., 2] * np.float32(0.072169)
    z = (lin[..., 0] * np.float32(0.019334) + lin[..., 1] * np.float32(0.119193) + lin[..., 2] * np.float32(0.950227)) / np.float32(1.088754)
    eps = np.float32(0.008856)
    fx = np.where(x > eps, np.cbrt(x), np.float32(7.787) * x + np.float32(16.0 / 116.0))
    fy = np.where(y > eps, np.cbrt(y), np.float32(7.787) * y + np.float32(16.0 / 116.0))
    fz = np.where(z > eps, np.cbrt(z), np.float32(7.787) * z + np.float32(16.0 / 116.0))
    l_star = np.where(y > eps, np.float32(116.0) * fy - np.float32(16.0), np.float32(903.3) * y)
    a_star = np.float32(500.0) * (fx - fy)
    b_star = np.float32(200.0) * (fy - fz)
    return np.stack([l_star * np.float32(2.55), a_star + np.float32(128.0), b_star + np.float32(128.0)], axis=-1)


def is_clean_flat_scan(image_rgb):
    h, w = image_rgb.shape[:2]
    im = resize_rgb(image_rgb, 512, 512, area=max(h, w) > 512)
    b = 10
    rgb_strips = [im[:b, :, :], im[-b:, :, :], im[:, :b, :], im[:, -b:, :]]
    lab_strips = [_rgb_to_lab_u8_scale(s) for s in rgb_strips]
    border_px = np.concatenate([s.reshape(-1, 3) for s in lab_strips], axis=0)
    border_std = float(np.std(border_px, axis=0).mean())
    if border_std >= 5.0:
        return False
    border_l = float(np.median(border_px[:, 0]))
    if border_l <= 52.0:
        return False
    side_meds = [np.median(s.reshape(-1, 3), axis=0) for s in lab_strips]
    side_spread = float(max(np.linalg.norm(a - b_) for i, a in enumerate(side_meds) for b_ in side_meds[i + 1:]))
    if side_spread >= 5.5:
        return False
    b2 = b + 2
    g_strips = [
        rgb_to_gray(im[:b2, :, :]).astype(np.float32),
        rgb_to_gray(im[-b2:, :, :]).astype(np.float32),
        rgb_to_gray(im[:, :b2, :]).astype(np.float32),
        rgb_to_gray(im[:, -b2:, :]).astype(np.float32),
    ]
    edge_vals = []
    for idx, gs in enumerate(g_strips):
        gx, gy = sobel_xy(gs)
        gm = np.hypot(gx, gy)
        if idx == 0:
            edge_vals.append(gm[:b, :].ravel())
        elif idx == 1:
            edge_vals.append(gm[-b:, :].ravel())
        elif idx == 2:
            edge_vals.append(gm[:, :b].ravel())
        else:
            edge_vals.append(gm[:, -b:].ravel())
    border_edge = float(np.concatenate(edge_vals).mean())
    if border_edge >= 9.0:
        return False
    ori, conf, _ = estimate_glyph_orientation(im, grid=33)
    good = conf > 0.35
    if int(good.sum()) >= 10:
        ang = np.degrees(0.5 * np.arctan2(ori[..., 1][good], ori[..., 0][good]))
        if float(np.abs(np.median(ang))) > 1.8 or float(np.std(ang)) > 3.2:
            return False
    return True


def apply_flat_fullframe_guard(flow_2hw, phys_dict, margin=0.12):
    p = phys_dict["paper_prob"]
    h, w = p.shape
    s = flow_2hw.shape[-1]
    pad = int(round(margin * (s - 1)))
    full = s + 2 * pad
    p0 = pad / (full - 1.0)
    p1 = (pad + s - 1.0) / (full - 1.0)
    x0, x1 = int(round(p0 * (w - 1))), int(round(p1 * (w - 1)))
    y0, y1 = int(round(p0 * (h - 1))), int(round(p1 * (h - 1)))
    inner_cov = float((p[y0:y1 + 1, x0:x1 + 1] > 0.5).mean())

    id_flow = identity_flow(s)
    best_epe = 1e9
    best_rot = 0
    for turns in range(4):
        rot = np.rot90(flow_2hw, turns, axes=(1, 2))
        epe = float(np.sqrt(((rot - id_flow) ** 2).sum(axis=0)).mean() * s)
        if epe < best_epe:
            best_epe = epe
            best_rot = turns

    rot_f = np.rot90(flow_2hw, best_rot, axes=(1, 2))
    l_in = float(np.median(rot_f[0, :, 0]))
    r_in = float(1.0 - np.median(rot_f[0, :, -1]))
    t_in = float(np.median(rot_f[1, 0, :]))
    b_in = float(1.0 - np.median(rot_f[1, -1, :]))

    dx = rot_f[:, :, 2:] - 2 * rot_f[:, :, 1:-1] + rot_f[:, :, :-2]
    dy = rot_f[:, 2:, :] - 2 * rot_f[:, 1:-1, :] + rot_f[:, :-2, :]
    curv = float(np.sqrt((dx * dx).sum(0)).mean() + np.sqrt((dy * dy).sum(0)).mean()) * s

    if inner_cov > 0.965 and best_epe < 14.0 and max(abs(l_in), abs(r_in), abs(t_in), abs(b_in)) < 0.040 and curv < 0.30:
        out_rot = np.rot90(id_flow, (-best_rot) % 4, axes=(1, 2)).astype(np.float32)
        return np.ascontiguousarray(out_rot), True
    return flow_2hw, False
