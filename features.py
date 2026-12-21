"""features.py (Bimantara) - ekstraksi kontur hierarkis & deskriptor fitur klasik.

Upgrade dari Tahap 1 untuk citra dunia nyata (RGB/BGR maupun grayscale) tanpa
Machine Learning, mengikuti kontrak antarmuka tim:
`extract_features(img_source, return_stages=False, config=None)`.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Any

import cv2
import numpy as np

from preprocess import get_default_config as _get_preprocess_defaults
from preprocess import preprocess_image

DEFAULT_FEATURE_CONFIG: dict[str, Any] = {
    "min_area_ratio": 0.001,        # filter noise proporsional (0.1% dari luas citra)
    "min_area": 40.0,               # batas bawah absolut piksel pasca-resize
    "max_area_ratio": 0.98,         # abaikan artefak penuh bingkai
    "epsilon_ratio": 0.02,          # rasio epsilon approxPolyDP terhadap perimeter
    "min_hole_area": 25.0,          # batas bawah piksel lubang internal
    "min_hole_area_ratio": 0.005,   # batas bawah luas lubang relatif terhadap objek induk
}


def get_default_config() -> dict[str, Any]:
    """Mengembalikan salinan konfigurasi default gabungan (preprocess + features)."""
    cfg = _get_preprocess_defaults()
    cfg.update(DEFAULT_FEATURE_CONFIG)
    return cfg


def _load_image_source(img_source: str | os.PathLike[str] | np.ndarray) -> np.ndarray:
    """Membaca citra dari path file atau memvalidasi array numpy."""
    if isinstance(img_source, (str, os.PathLike)):
        path_str = os.fspath(img_source)
        if not os.path.isfile(path_str):
            raise FileNotFoundError(f"Citra tidak ditemukan: {path_str}")
        img = cv2.imread(path_str, cv2.IMREAD_UNCHANGED)
        if img is None:
            # Fallback aman untuk path dengan karakter non-ASCII di Windows
            raw = np.fromfile(path_str, dtype=np.uint8)
            if raw.size > 0:
                img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Citra tidak dapat dibaca atau format rusak: {path_str}")
        return img

    if isinstance(img_source, np.ndarray):
        if img_source.size == 0:
            raise ValueError("Array citra masukan kosong.")
        return img_source

    raise TypeError(
        f"img_source harus berupa path (str) atau numpy.ndarray, bukan {type(img_source).__name__}"
    )


def _compute_eccentricity(moments: dict[str, float]) -> float:
    """Menghitung eccentricity (0..1) dari momen pusat orde-2 (ekuivalen regionprops)."""
    m00 = moments["m00"]
    if m00 <= 1e-12:
        return 0.0
    u20 = moments["mu20"] / m00
    u02 = moments["mu02"] / m00
    u11 = moments["mu11"] / m00

    common = math.sqrt(max(0.0, (u20 - u02) ** 2 + 4.0 * (u11 ** 2)))
    lambda1 = 0.5 * (u20 + u02 + common)
    lambda2 = max(0.0, 0.5 * (u20 + u02 - common))
    if lambda1 <= 1e-12:
        return 0.0
    ratio = min(1.0, max(0.0, lambda2 / lambda1))
    return float(math.sqrt(max(0.0, 1.0 - ratio)))


def _compute_log_hu_moments(moments: dict[str, float]) -> list[float]:
    """Menghitung 7 nilai log-transformed Hu Moments yang bebas NaN/Inf."""
    hu_raw = cv2.HuMoments(moments).flatten()
    hu_log: list[float] = []
    for val in hu_raw:
        v = float(val)
        if abs(v) > 1e-30:
            hu_log.append(float(-math.copysign(1.0, v) * math.log10(abs(v))))
        else:
            hu_log.append(0.0)
    return hu_log


def _color_moments_on_mask(
    roi_img: np.ndarray,
    roi_mask: np.ndarray,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Menghitung (mean, std) per kanal hanya pada piksel mask objek."""
    mean_arr, std_arr = cv2.meanStdDev(roi_img, mask=roi_mask)
    mean_t = (float(mean_arr[0, 0]), float(mean_arr[1, 0]), float(mean_arr[2, 0]))
    std_t = (float(std_arr[0, 0]), float(std_arr[1, 0]), float(std_arr[2, 0]))
    return mean_t, std_t


def extract_features_from_mask(
    mask_biner: np.ndarray,
    orig_bgr: np.ndarray,
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Ekstraksi kontur dan deskriptor langsung dari mask biner dan citra BGR."""
    cfg = get_default_config()
    if config:
        for key, value in config.items():
            if value is not None:
                cfg[key] = value

    h_img, w_img = mask_biner.shape[:2]
    total_pixels = float(h_img * w_img) if (h_img > 0 and w_img > 0) else 1.0

    min_area_ratio = max(0.0, float(cfg.get("min_area_ratio", 0.001)))
    min_area_abs = max(0.0, float(cfg.get("min_area", 40.0)))
    max_area_ratio = float(cfg.get("max_area_ratio", 0.98))
    epsilon_ratio = max(1e-4, float(cfg.get("epsilon_ratio", 0.02)))
    min_hole_area = max(1.0, float(cfg.get("min_hole_area", 25.0)))
    min_hole_area_ratio = max(0.0, float(cfg.get("min_hole_area_ratio", 0.005)))

    min_area_px = max(min_area_abs, min_area_ratio * total_pixels)

    # Ekstraksi kontur 2-level (kontur luar + lubang internal)
    contours, hierarchy = cv2.findContours(
        mask_biner, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours or hierarchy is None:
        return []

    hier = hierarchy[0]
    hsv_img = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2HSV)
    lab_img = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2LAB)

    features_list: list[dict[str, Any]] = []

    for idx, cnt in enumerate(contours):
        # Ambil hanya kontur luar (parent == -1 pada RETR_CCOMP)
        if hier[idx][3] != -1:
            continue

        outer_area = float(cv2.contourArea(cnt))
        if outer_area < min_area_px:
            continue

        # Kumpulkan lubang internal valid milik kontur luar ini
        valid_holes: list[np.ndarray] = []
        hole_area_total = 0.0
        hole_thresh = max(min_hole_area, min_hole_area_ratio * outer_area)
        child_idx = int(hier[idx][2])
        while child_idx != -1:
            h_cnt = contours[child_idx]
            h_area = float(cv2.contourArea(h_cnt))
            if h_area >= hole_thresh:
                valid_holes.append(h_cnt)
                hole_area_total += h_area
            child_idx = int(hier[child_idx][0])

        net_area = outer_area - hole_area_total
        area = float(net_area if net_area > 0.0 else outer_area)
        area_ratio = float(area / total_pixels)
        if area < min_area_px or area_ratio > max_area_ratio:
            continue

        perimeter = float(cv2.arcLength(cnt, True))
        if perimeter <= 1e-9:
            continue

        # Jumlah titik sudut (approxPolyDP)
        approx = cv2.approxPolyDP(cnt, epsilon_ratio * perimeter, True)
        vertices = int(len(approx))

        # Aspect ratio & extent dari minAreaRect (invarian terhadap rotasi)
        _, (w_rect, h_rect), _ = cv2.minAreaRect(cnt)
        short_side = min(float(w_rect), float(h_rect))
        long_side = max(float(w_rect), float(h_rect))
        aspect_ratio = float(long_side / short_side) if short_side > 1e-9 else 0.0
        rect_area = float(w_rect * h_rect)
        extent = float(area / rect_area) if rect_area > 1e-9 else 0.0

        # Circularity & Solidity
        circularity = float((4.0 * math.pi * area) / (perimeter * perimeter))
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(area / hull_area) if hull_area > 1e-9 else 0.0

        # Jumlah lubang & Euler number
        holes = int(len(valid_holes))
        euler_number = int(1 - holes)

        # Bounding box & mask lokal objek (kontur luar dikurangi lubang)
        x, y, w, h = cv2.boundingRect(cnt)
        roi_mask = np.zeros((h, w), dtype=np.uint8)
        offset_pt = np.array([[[x, y]]], dtype=np.int32)
        cv2.drawContours(roi_mask, [cnt - offset_pt], -1, 255, thickness=cv2.FILLED)
        if valid_holes:
            shifted_holes = [hc - offset_pt for hc in valid_holes]
            cv2.drawContours(roi_mask, shifted_holes, -1, 0, thickness=cv2.FILLED)

        if cv2.countNonZero(roi_mask) == 0:
            continue

        # Momen dari mask objek lokal (akurat untuk objek solid maupun berlubang)
        moments = cv2.moments(roi_mask, binaryImage=True)
        eccentricity = _compute_eccentricity(moments)
        hu_moments = _compute_log_hu_moments(moments)

        # Color moments (HSV & Lab) hanya pada piksel objek
        hsv_roi = hsv_img[y : y + h, x : x + w]
        lab_roi = lab_img[y : y + h, x : x + w]
        color_hsv_mean, color_hsv_std = _color_moments_on_mask(hsv_roi, roi_mask)
        color_lab_mean, color_lab_std = _color_moments_on_mask(lab_roi, roi_mask)

        features_list.append(
            {
                "contour": cnt,
                "bbox": (int(x), int(y), int(w), int(h)),
                "area": area,
                "area_ratio": area_ratio,
                "perimeter": perimeter,
                "vertices": vertices,
                "aspect_ratio": aspect_ratio,
                "circularity": circularity,
                "solidity": solidity,
                "extent": extent,
                "eccentricity": eccentricity,
                "holes": holes,
                "euler_number": euler_number,
                "hu_moments": hu_moments,
                "color_hsv_mean": color_hsv_mean,
                "color_hsv_std": color_hsv_std,
                "color_lab_mean": color_lab_mean,
                "color_lab_std": color_lab_std,
            }
        )

    # Urutkan kiri -> kanan (bbox x), lalu atas -> bawah (bbox y)
    features_list.sort(key=lambda item: (item["bbox"][0], item["bbox"][1]))
    return features_list


def extract_features(
    img_source: str | os.PathLike[str] | np.ndarray,
    return_stages: bool = False,
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Ekstraksi kontur dan deskriptor geometri, morfologi, Hu Moments, dan Color Moments.

    Menerima path citra (`str`) atau citra BGR/grayscale (`np.ndarray`).
    Mengembalikan `list[dict]` terurut kiri->kanan lalu atas->bawah berdasarkan `bbox`,
    atau `(features_list, stages)` bila `return_stages=True`.
    """
    cfg = get_default_config()
    if config:
        for key, value in config.items():
            if value is not None:
                cfg[key] = value

    img_in = _load_image_source(img_source)
    mask_biner, stages = preprocess_image(img_in, config=cfg)
    features_list = extract_features_from_mask(mask_biner, stages["original"], config=cfg)

    if return_stages:
        return features_list, stages
    return features_list


def _make_demo_image() -> np.ndarray:
    """Membuat citra warna sintetis berisi 3 objek (termasuk 1 berlubang) untuk uji mandiri."""
    img = np.full((480, 640, 3), (235, 240, 245), dtype=np.uint8)
    # 1. Ring biru berlubang (kiri)
    cv2.circle(img, (130, 240), 70, (200, 120, 40), -1)
    cv2.circle(img, (130, 240), 28, (235, 240, 245), -1)
    # 2. Persegi panjang hijau miring (tengah)
    rect_box = cv2.boxPoints(((330, 230), (140, 55), 25))
    cv2.fillPoly(img, [np.int32(rect_box)], (60, 150, 70))
    # 3. Lingkaran merah solid (kanan)
    cv2.circle(img, (520, 250), 60, (50, 60, 195), -1)
    return img


def _save_stages_preview(stages: dict[str, np.ndarray], out_path: str) -> None:
    """Menyimpan grid 2x2 dari 4 tahapan pipeline (original, preprocessed, segmented, morphology)."""
    order = ("original", "preprocessed", "segmented", "morphology")
    h, w = stages["original"].shape[:2]
    target_w = min(480, w)
    target_h = max(1, int(round(h * target_w / float(w))))

    panels: list[np.ndarray] = []
    for key in order:
        frame = stages[key]
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        tile = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (190, 26), (0, 0, 0), -1)
        cv2.putText(
            tile,
            key,
            (8, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
        panels.append(tile)

    grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
    parent_dir = os.path.dirname(os.path.abspath(out_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    cv2.imwrite(out_path, grid)


def _print_feature_table(source_label: str, results: list[dict[str, Any]]) -> None:
    print(f"Sumber citra: {source_label} | Total objek terdeteksi: {len(results)}\n")
    header = (
        f"{'No':<3} {'BBox (x,y,w,h)':<21} {'Area%':>6} {'Vert':>4} {'AR':>5} "
        f"{'Circ':>6} {'Solid':>6} {'Ext':>5} {'Ecc':>5} {'Hol':>3} {'Eul':>4} "
        f"{'HSV_mean':<19} {'Lab_mean':<19}"
    )
    print(header)
    print("-" * len(header))
    for i, f in enumerate(results, start=1):
        hsv_s = f"({f['color_hsv_mean'][0]:5.1f},{f['color_hsv_mean'][1]:5.1f},{f['color_hsv_mean'][2]:5.1f})"
        lab_s = f"({f['color_lab_mean'][0]:5.1f},{f['color_lab_mean'][1]:5.1f},{f['color_lab_mean'][2]:5.1f})"
        print(
            f"{i:<3} {str(f['bbox']):<21} {f['area_ratio']*100:>5.2f}% "
            f"{f['vertices']:>4d} {f['aspect_ratio']:>5.2f} {f['circularity']:>6.3f} "
            f"{f['solidity']:>6.3f} {f['extent']:>5.3f} {f['eccentricity']:>5.3f} "
            f"{f['holes']:>3d} {f['euler_number']:>4d} {hsv_s:<19} {lab_s:<19}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Uji mandiri ekstraksi fitur klasik (features.py - Bimantara)."
    )
    parser.add_argument(
        "image",
        nargs="?",
        default=None,
        help="Path citra uji (opsional; tanpa argumen akan memakai citra demo sintetis).",
    )
    parser.add_argument(
        "--seg-method",
        default=None,
        choices=["auto", "lab_distance", "otsu", "adaptive"],
        help="Override metode segmentasi.",
    )
    parser.add_argument(
        "--save-preview",
        default=None,
        help="Path file output gambar preview 4 tahap pipeline (opsional).",
    )
    args = parser.parse_args()

    run_cfg = {"seg_method": args.seg_method} if args.seg_method else None
    if args.image is None:
        demo_img = _make_demo_image()
        feats, stage_imgs = extract_features(demo_img, return_stages=True, config=run_cfg)
        _print_feature_table("<citra_demo_sintetis>", feats)
    else:
        feats, stage_imgs = extract_features(args.image, return_stages=True, config=run_cfg)
        _print_feature_table(args.image, feats)

    if args.save_preview:
        _save_stages_preview(stage_imgs, args.save_preview)
        print(f"\nPreview tahapan disimpan ke: {args.save_preview}")
