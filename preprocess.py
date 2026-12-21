"""preprocess.py (Bimantara) - pra-pemrosesan, segmentasi, dan morfologi biner klasik.

Menyediakan `preprocess_image(img_bgr, config=None) -> (mask_biner, stages)` sesuai
kontrak tim untuk citra dunia nyata (RGB/BGR maupun grayscale) tanpa Machine Learning.
"""
from __future__ import annotations

import os
import sys
from typing import Any

import cv2
import numpy as np

DEFAULT_CONFIG: dict[str, Any] = {
    "max_side": 1000,
    "blur_ksize": 5,
    "blur_method": "gaussian",      # "gaussian" | "median" | "bilateral"
    "use_clahe": False,
    "clahe_clip": 2.0,
    "seg_method": "auto",           # "auto" | "lab_distance" | "otsu" | "adaptive"
    "lab_weight_l": 0.22,
    "lab_weight_ab": 1.0,
    "auto_shadow_suppression": True,
    "min_lab_dist": 11.0,
    "thresh_offset": 0.0,
    "adaptive_block_size": 51,
    "adaptive_c": 7.0,
    "open_ksize": 3,
    "close_ksize": 5,
    "open_iterations": 1,
    "close_iterations": 1,
    "morph_shape": "ellipse",       # "ellipse" | "rect"
}


def get_default_config() -> dict[str, Any]:
    """Mengembalikan salinan konfigurasi default pra-pemrosesan & segmentasi."""
    return dict(DEFAULT_CONFIG)


def _merge_config(config: dict[str, Any] | None) -> dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    if config:
        for key, value in config.items():
            if value is not None:
                cfg[key] = value
    return cfg


def _to_odd_ksize(value: int, minimum: int = 1) -> int:
    k = int(round(value))
    if k < minimum:
        k = minimum
    if k > 1 and k % 2 == 0:
        k += 1
    return k


def _normalize_input(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """Pastikan citra bertipe uint8 3-kanal BGR dan deteksi apakah sumbernya grayscale."""
    if img is None or not isinstance(img, np.ndarray) or img.size == 0:
        raise ValueError("Citra masukan kosong atau tidak valid.")

    arr = img
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR), True

    if arr.ndim == 3 and arr.shape[2] == 1:
        gray = arr[:, :, 0]
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), True

    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Format dimensi citra tidak didukung: {arr.shape}")

    # Cek apakah citra 3-kanal sebenarnya grayscale (B == G == R)
    b, g, r = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    diff_bg = np.max(np.abs(b.astype(np.int16) - g.astype(np.int16)))
    diff_gr = np.max(np.abs(g.astype(np.int16) - r.astype(np.int16)))
    is_gray = bool(diff_bg <= 2 and diff_gr <= 2)
    return arr, is_gray


def _resize_proportional(img_bgr: np.ndarray, max_side: int) -> np.ndarray:
    """Perkecil citra secara proporsional bila sisi terpanjang melebihi `max_side`."""
    if max_side <= 0:
        return img_bgr.copy()
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img_bgr.copy()
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _apply_preprocessing(img_bgr: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Reduksi noise dan (opsional) normalisasi kontras lokal CLAHE pada kanal L."""
    ksize = _to_odd_ksize(cfg["blur_ksize"], minimum=1)
    method = str(cfg.get("blur_method", "gaussian")).lower()

    if ksize <= 1:
        denoised = img_bgr.copy()
    elif method == "median":
        denoised = cv2.medianBlur(img_bgr, ksize)
    elif method == "bilateral":
        denoised = cv2.bilateralFilter(img_bgr, d=ksize, sigmaColor=50, sigmaSpace=50)
    else:
        denoised = cv2.GaussianBlur(img_bgr, (ksize, ksize), 0)

    if bool(cfg.get("use_clahe", False)):
        clip = max(0.5, float(cfg.get("clahe_clip", 2.0)))
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        denoised = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    return denoised


def _ensure_dark_background(binary_img: np.ndarray) -> np.ndarray:
    """Memastikan latar belakang hitam (0) dan objek putih (255) berdasarkan piksel tepi."""
    h, w = binary_img.shape[:2]
    mh = max(2, int(round(h * 0.03)))
    mw = max(2, int(round(w * 0.03)))
    border = np.concatenate([
        binary_img[:mh, :].ravel(),
        binary_img[-mh:, :].ravel(),
        binary_img[:, :mw].ravel(),
        binary_img[:, -mw:].ravel(),
    ])
    if float(np.mean(border)) > 127.0:
        return cv2.bitwise_not(binary_img)
    return binary_img


def _estimate_background_lab(
    lab: np.ndarray,
    strip_frac: float = 0.03,
    corner_frac: float = 0.07,
    bin_ab: float = 6.0,
    bin_l: float = 28.0,
) -> tuple[np.ndarray, float, float, tuple[np.ndarray, np.ndarray]]:
    """Estimasi warna latar (L_plane, bg_a, bg_b) secara robust dari histogram tepi & sudut.

    - Menemukan modus kromatisitas (a, b) pada pita tepi & sudut citra (tahan pencahayaan
      tidak merata dan bayangan tipis).
    - Menyesuaikan bidang iluminasi linear 2-pass pada kanal L latar agar gradasi lampu
      pada permukaan meja/kertas terkompensasi tanpa meratakan objek interior.
    """
    h, w = lab.shape[:2]
    mh = max(4, int(round(h * strip_frac)))
    mw = max(4, int(round(w * strip_frac)))
    bmask = np.zeros((h, w), dtype=bool)
    bmask[:mh, :] = True
    bmask[-mh:, :] = True
    bmask[:, :mw] = True
    bmask[:, -mw:] = True

    ch = max(6, int(round(h * corner_frac)))
    cw = max(6, int(round(w * corner_frac)))
    cmask = np.zeros((h, w), dtype=bool)
    cmask[:ch, :cw] = True
    cmask[:ch, -cw:] = True
    cmask[-ch:, :cw] = True
    cmask[-ch:, -cw:] = True

    smask = bmask | cmask
    ys, xs = np.where(smask)
    bpix = lab[ys, xs]
    weights = np.where(cmask[ys, xs], 1.5, 1.0)

    img_sub = lab[::4, ::4, 0]
    img_med_l = float(np.median(img_sub))
    img_p75_l = float(np.percentile(img_sub, 75))
    img_bright_frac = float(np.mean(img_sub > 65.0))
    border_dark_frac = float(np.mean(bpix[:, 0] < 48.0))
    border_p25_l = float(np.percentile(bpix[:, 0], 25))

    # Hindari memilih ruang gelap di luar meja ketika interior citra terang/menengah
    suppress_dark = (img_med_l > 55.0) and (img_bright_frac > 0.35)
    if suppress_dark:
        non_dark = bpix[:, 0] >= 55.0
        if float(np.mean(non_dark)) < 0.45:
            gy, gx = np.mgrid[h // 10 : 9 * h // 10 : 8, w // 10 : 9 * w // 10 : 8]
            gy, gx = gy.ravel(), gx.ravel()
            gpix = lab[gy, gx]
            ys = np.concatenate([ys, gy])
            xs = np.concatenate([xs, gx])
            bpix = np.vstack([bpix, gpix])
            weights = np.concatenate([weights, np.full(len(gy), 0.7)])
            non_dark = bpix[:, 0] >= 55.0
        if int(np.sum(non_dark)) >= 60:
            ys = ys[non_dark]
            xs = xs[non_dark]
            bpix = bpix[non_dark]
            weights = weights[non_dark]

    qa = np.floor(bpix[:, 1] / bin_ab).astype(np.int32)
    qb = np.floor(bpix[:, 2] / bin_ab).astype(np.int32)
    b_keys = qa * 1000 + qb
    uniq = np.unique(b_keys)
    tot_w = float(weights.sum()) or 1.0
    b_map = {int(k): float(weights[b_keys == k].sum()) / tot_w for k in uniq}

    best_score = -1.0
    best_ab = (0, 0)
    for k in uniq:
        a0, b0 = divmod(int(k), 1000)
        b_score = sum(
            b_map.get((a0 + da) * 1000 + (b0 + db), 0.0)
            for da in (-1, 0, 1)
            for db in (-1, 0, 1)
        )
        mask_c = (np.abs(qa - a0) <= 1) & (np.abs(qb - b0) <= 1)
        med_l = float(np.median(bpix[mask_c, 0]))
        # Hindari memilih celah gelap di sudut/pinggir bila mayoritas latar tidak gelap
        is_dark_void = (med_l < 48.0) and (border_dark_frac < 0.65) and (img_med_l > 45.0)
        dark_pen = 0.20 if is_dark_void else 1.0
        score = b_score * dark_pen
        if score > best_score:
            best_score = score
            best_ab = (a0, b0)

    a0, b0 = best_ab
    in_chroma = (np.abs(qa - a0) <= 1) & (np.abs(qb - b0) <= 1)
    in_l_vals = bpix[in_chroma, 0]
    q_l = np.floor(in_l_vals / bin_l).astype(np.int32)
    u_l, c_l = np.unique(q_l, return_counts=True)
    l_map = {int(k): int(c) for k, c in zip(u_l, c_l)}

    penalize_dark_bins = suppress_dark or (border_dark_frac < 0.65 and img_med_l > 45.0)

    def _l_bin_score(k_val: int) -> float:
        s = 0.0
        for dk in (-1, 0, 1):
            kk = k_val + dk
            cnt = float(l_map.get(kk, 0))
            if penalize_dark_bins and (kk + 0.5) * bin_l < 48.0:
                cnt *= 0.15
            s += cnt
        return s

    best_l = int(max(u_l, key=lambda kv: _l_bin_score(int(kv))))
    bg_inliers = in_chroma & (np.abs(bpix[:, 0] - (best_l + 0.5) * bin_l) <= 45.0)
    if int(np.sum(bg_inliers)) < 30:
        bg_inliers = in_chroma

    bg_pix = bpix[bg_inliers]
    bg_a = float(np.median(bg_pix[:, 1]))
    bg_b = float(np.median(bg_pix[:, 2]))
    bg_l_med = float(np.median(bg_pix[:, 0]))
    bg_chroma = float(np.hypot(bg_a - 128.0, bg_b - 128.0))

    # Untuk foto flash pada permukaan netral dengan tepi gelap (vignetting radial),
    # fit permukaan iluminasi kuadratik 2D pada piksel ber-chroma latar.
    is_flash_neutral = (
        suppress_dark
        and bg_chroma < 10.0
        and border_dark_frac > 0.25
        and (img_p75_l - border_p25_l > 45.0)
    )
    if is_flash_neutral:
        gy, gx = np.mgrid[0:h:6, 0:w:6]
        gy, gx = gy.ravel(), gx.ravel()
        gpix = lab[gy, gx]
        ch_ok = (np.hypot(gpix[:, 1] - bg_a, gpix[:, 2] - bg_b) <= 6.5) & (gpix[:, 0] >= 65.0)
        if int(np.sum(ch_ok)) >= 100:
            fx = (gx[ch_ok].astype(np.float32) / float(w)) - 0.5
            fy = (gy[ch_ok].astype(np.float32) / float(h)) - 0.5
            fl = gpix[ch_ok, 0]
            design_q = np.column_stack([np.ones_like(fx), fx, fy, fx * fx, fx * fy, fy * fy])
            reg = np.diag([0.0, 2.0, 2.0, 12.0, 12.0, 12.0]).astype(np.float32)
            coef_q = np.linalg.solve(design_q.T @ design_q + reg, design_q.T @ fl)
            resid_q = np.abs(fl - design_q @ coef_q)
            mad_q = float(np.median(resid_q)) * 1.4826 + 1e-5
            keep_q = resid_q <= max(14.0, 2.5 * mad_q)
            if int(np.sum(keep_q)) >= 80:
                dk = design_q[keep_q]
                coef_q = np.linalg.solve(dk.T @ dk + reg, dk.T @ fl[keep_q])
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            xn = (xx / float(w)) - 0.5
            yn = (yy / float(h)) - 0.5
            l_plane = (
                coef_q[0]
                + coef_q[1] * xn
                + coef_q[2] * yn
                + coef_q[3] * xn * xn
                + coef_q[4] * xn * yn
                + coef_q[5] * yn * yn
            )
            lo_clip = max(45.0, float(np.percentile(fl[keep_q], 10)) - 25.0)
            hi_clip = min(240.0, float(np.percentile(fl[keep_q], 95)) + 15.0)
            l_plane = np.clip(l_plane, lo_clip, hi_clip)
            return l_plane, bg_a, bg_b, (gy[ch_ok][keep_q], gx[ch_ok][keep_q])

    # Fit bidang iluminasi linear 2-pass pada piksel latar yang tersebar di tepi
    in_x = xs[bg_inliers].astype(np.float32) / float(w)
    in_y = ys[bg_inliers].astype(np.float32) / float(h)
    in_l = bg_pix[:, 0]
    l_plane = np.full((h, w), bg_l_med, dtype=np.float32)

    if in_x.std() > 0.20 and in_y.std() > 0.20 and len(in_l) >= 80:
        design = np.column_stack([np.ones_like(in_x), in_x, in_y])
        coef, _, _, _ = np.linalg.lstsq(design, in_l, rcond=None)
        resid = np.abs(in_l - design @ coef)
        mad = float(np.median(resid)) * 1.4826 + 1e-5
        keep = resid <= max(15.0, 2.5 * mad)
        if int(np.sum(keep)) >= 50 and in_x[keep].std() > 0.18 and in_y[keep].std() > 0.18:
            coef, _, _, _ = np.linalg.lstsq(design[keep], in_l[keep], rcond=None)
        coef[1] = float(np.clip(coef[1], -45.0, 45.0))
        coef[2] = float(np.clip(coef[2], -45.0, 45.0))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        l_plane = coef[0] + coef[1] * (xx / float(w)) + coef[2] * (yy / float(h))

    return l_plane, bg_a, bg_b, (ys[bg_inliers], xs[bg_inliers])


def _segment_lab_distance(img_bgr: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Segmentasi berbasis jarak warna berbobot terhadap latar pada ruang CIE Lab."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_plane, bg_a, bg_b, (by, bx) = _estimate_background_lab(lab)

    w_l_base = max(0.0, float(cfg.get("lab_weight_l", 0.22)))
    w_ab = max(0.0, float(cfg.get("lab_weight_ab", 1.0)))
    min_dist = max(1.0, float(cfg.get("min_lab_dist", 11.0)))
    offset = float(cfg.get("thresh_offset", 0.0))

    # Redam bobot luminansi L secara adaptif pada latar berkroma (mis. meja kayu)
    # serta redam bayangan lembut akromatik pada permukaan terang netral (mis. meja marmer)
    # agar bayangan tipis tidak menjembatani kontur antar-objek.
    d_l_raw = lab[:, :, 0] - l_plane
    d_a = (lab[:, :, 1] - bg_a) * w_ab
    d_b = (lab[:, :, 2] - bg_b) * w_ab
    if bool(cfg.get("auto_shadow_suppression", True)):
        bg_chroma = float(np.hypot(bg_a - 128.0, bg_b - 128.0))
        t_ch = float(np.clip((bg_chroma - 6.5) / 8.5, 0.0, 1.0))
        w_l = w_l_base * (1.0 - 0.65 * t_ch)
        d_ab_raw = np.hypot(lab[:, :, 1] - bg_a, lab[:, :, 2] - bg_b)
        is_soft_shadow = (
            (d_l_raw < 0.0)
            & (l_plane > 85.0)
            & (lab[:, :, 0] > np.maximum(64.0, l_plane * 0.46))
            & (d_ab_raw < 6.0)
        )
        d_l = d_l_raw * np.where(is_soft_shadow, w_l * 0.55, w_l)
    else:
        d_l = d_l_raw * w_l_base

    dist = np.sqrt(d_l * d_l + d_a * d_a + d_b * d_b)

    bg_d = dist[by, bx]
    bg_med = float(np.median(bg_d))
    bg_mad = float(np.median(np.abs(bg_d - bg_med))) * 1.4826
    bg_p95 = float(np.percentile(bg_d, 95))

    # Otsu pada rentang terklip [0, 40] agar objek kontras ekstrem tidak menenggelamkan objek halus
    dist_clip = np.clip((dist / 40.0) * 255.0, 0.0, 255.0).astype(np.uint8)
    otsu_u8, _ = cv2.threshold(dist_clip, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_d = (float(otsu_u8) / 255.0) * 40.0

    bg_bound = max(min_dist, bg_med + 3.5 * bg_mad, bg_p95 * 1.25)
    t_used = max(1.0, max(bg_bound, min(otsu_d, bg_bound * 1.4)) + offset)

    return np.where(dist >= t_used, 255, 0).astype(np.uint8)


def _segment_otsu(img_bgr: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Segmentasi Otsu pada citra grayscale dengan pengaman citra kosong & auto-invert."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    p02, p98 = np.percentile(gray, [2, 98])
    if float(p98 - p02) < 12.0:
        return np.zeros_like(gray, dtype=np.uint8)

    offset = float(cfg.get("thresh_offset", 0.0))
    otsu_t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t_used = float(np.clip(otsu_t + offset, 1.0, 254.0))
    _, binary = cv2.threshold(gray, t_used, 255, cv2.THRESH_BINARY)
    return _ensure_dark_background(binary)


def _segment_adaptive(img_bgr: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Segmentasi Adaptive Gaussian Thresholding + auto-invert tepi."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    p02, p98 = np.percentile(gray, [2, 98])
    if float(p98 - p02) < 12.0:
        return np.zeros_like(gray, dtype=np.uint8)

    block = _to_odd_ksize(cfg.get("adaptive_block_size", 51), minimum=3)
    c_val = float(cfg.get("adaptive_c", 7.0)) + float(cfg.get("thresh_offset", 0.0))
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        c_val,
    )
    return _ensure_dark_background(binary)


def _apply_morphology(binary_mask: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Operasi morfologi biner: opening (buang noise) lalu closing (tutup celah kecil)."""
    shape_name = str(cfg.get("morph_shape", "ellipse")).lower()
    morph_shape = cv2.MORPH_RECT if shape_name == "rect" else cv2.MORPH_ELLIPSE

    open_k = _to_odd_ksize(cfg.get("open_ksize", 5), minimum=1)
    close_k = _to_odd_ksize(cfg.get("close_ksize", 7), minimum=1)
    open_iter = max(0, int(cfg.get("open_iterations", 1)))
    close_iter = max(0, int(cfg.get("close_iterations", 1)))

    cleaned = binary_mask.copy()
    if open_k > 1 and open_iter > 0:
        k_open = cv2.getStructuringElement(morph_shape, (open_k, open_k))
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, k_open, iterations=open_iter)

    if close_k > 1 and close_iter > 0:
        k_close = cv2.getStructuringElement(morph_shape, (close_k, close_k))
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close, iterations=close_iter)

    return cleaned


def preprocess_image(
    img_bgr: np.ndarray,
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Menghasilkan `(mask_biner, stages)` dari citra BGR atau grayscale.

    - `mask_biner`: citra uint8 biner 2D (latar=0, objek=255).
    - `stages`: dict citra per tahap untuk visualisasi dengan key wajib:
      `'original'`, `'preprocessed'`, `'segmented'`, `'morphology'`.
    """
    cfg = _merge_config(config)
    norm_bgr, is_gray = _normalize_input(img_bgr)

    # 1. Resize proporsional
    original = _resize_proportional(norm_bgr, int(cfg["max_side"]))

    # 2. Pra-pemrosesan (reduksi noise & opsional CLAHE)
    preprocessed = _apply_preprocessing(original, cfg)

    # 3. Segmentasi foreground-background
    seg_method = str(cfg.get("seg_method", "auto")).lower()
    if seg_method == "auto":
        effective_method = "otsu" if is_gray else "lab_distance"
    else:
        effective_method = seg_method

    if effective_method == "otsu":
        segmented = _segment_otsu(preprocessed, cfg)
    elif effective_method == "adaptive":
        segmented = _segment_adaptive(preprocessed, cfg)
    elif effective_method == "lab_distance":
        segmented = _segment_lab_distance(preprocessed, cfg)
    else:
        raise ValueError(
            f"seg_method tidak dikenal: {seg_method!r} "
            "(pilih 'auto', 'lab_distance', 'otsu', atau 'adaptive')"
        )

    # 4. Operasi morfologi biner
    morphology = _apply_morphology(segmented, cfg)

    stages: dict[str, np.ndarray] = {
        "original": original,
        "preprocessed": preprocessed,
        "segmented": segmented,
        "morphology": morphology,
    }
    return morphology, stages


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Pemakaian: python preprocess.py <path_citra> [seg_method]")
        sys.exit(1)

    path = sys.argv[1]
    img_in = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img_in is None:
        print(f"Gagal membaca citra: {path}", file=sys.stderr)
        sys.exit(1)

    run_cfg = {"seg_method": sys.argv[2]} if len(sys.argv) >= 3 else None
    mask, stage_dict = preprocess_image(img_in, config=run_cfg)
    fg_ratio = 100.0 * float(np.count_nonzero(mask)) / float(mask.size)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_cnts = [c for c in contours if cv2.contourArea(c) >= 0.001 * mask.size]

    print(f"Citra: {os.path.basename(path)} | Shape pasca-resize: {mask.shape[1]}x{mask.shape[0]}")
    print(f"Stages: {list(stage_dict.keys())}")
    print(f"Cakupan foreground: {fg_ratio:.2f}% | Kontur (>=0.1% area): {len(valid_cnts)}")
