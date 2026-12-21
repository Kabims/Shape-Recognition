"""Shared classical CV pipelines, dataset loaders, and formatting helpers.

Reuses:
- Tahap 1 (Shape recognition): `legacy_tahap1/classifier.py` + binary contour pipeline
- Tahap 2 (Object recognition): `main.analyze()` (with contract fallback mock)
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from features import extract_features as extract_object_features
from features import get_default_config as get_object_default_config

BASE_DIR = Path(__file__).resolve().parent.parent
TAHAP1_DIR = BASE_DIR / "legacy_tahap1"
TAHAP1_DATASET_DIR = TAHAP1_DIR / "dataset"
TAHAP2_DATASET_DIR = BASE_DIR / "dataset"
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

SHAPE_LABELS_FALLBACK: list[str] = [
    "lingkaran",
    "segitiga",
    "kotak",
    "bintang",
    "segilima",
]

SHAPE_COLORS: dict[str, tuple[int, int, int]] = {
    "lingkaran": (255, 160, 0),
    "segitiga": (0, 220, 90),
    "kotak": (255, 110, 80),
    "bintang": (0, 200, 255),
    "segilima": (230, 80, 255),
}

SHAPE_DEFAULT_CONFIG: dict[str, Any] = {
    "thresh_val": 127,
    "open_ksize": 3,
    "min_area": 40.0,
    "epsilon_ratio": 0.02,
}

SHAPE_STAGE_SPECS: list[tuple[str, str, str]] = [
    ("original", "1. Citra asli", "Citra masukan grayscale."),
    ("binary", "2. Binarisasi", "Thresholding & normalisasi latar hitam."),
    ("morphology", "3. Morfologi", "Opening untuk membersihkan noise kecil."),
    ("overlay", "4. Hasil deteksi", "Kontur dan label tiap bentuk terdeteksi."),
]

OBJECT_STAGE_SPECS: list[tuple[str, str, str]] = [
    ("original", "1. Citra asli", "Citra masukan setelah normalisasi & resize."),
    ("preprocessed", "2. Pra-pemrosesan", "Reduksi noise dan penyesuaian kontras."),
    ("segmented", "3. Segmentasi", "Mask biner pemisahan latar dan objek."),
    ("morphology", "4. Morfologi", "Opening & closing untuk merapikan kontur."),
    ("overlay", "5. Hasil deteksi", "Kontur, bounding box, dan label objek."),
]

OBJECT_DEFAULT_CONFIG: dict[str, Any] = get_object_default_config()

OBJECT_PARAM_KEYS: tuple[str, ...] = (
    "seg_method",
    "max_side",
    "blur_method",
    "blur_ksize",
    "use_clahe",
    "auto_shadow_suppression",
    "lab_weight_l",
    "min_lab_dist",
    "thresh_offset",
    "adaptive_block_size",
    "adaptive_c",
    "morph_shape",
    "open_ksize",
    "close_ksize",
    "min_area_ratio",
    "epsilon_ratio",
)


# ---------------------------------------------------------------------------
# Generic image, encoding, and ground-truth utilities
# ---------------------------------------------------------------------------


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray | None:
    """Decode raw image bytes into an OpenCV ndarray (UNCHANGED)."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)


def _to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert any 2D/BGR/BGRA ndarray into uint8 2D grayscale."""
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 1:
        return img[:, :, 0]
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        bgr = img[:, :, :3].astype(np.float32)
        composited = (bgr * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
        return cv2.cvtColor(composited, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def to_display_rgb(img: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR/BGRA/grayscale array for `st.image`."""
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    return img


def encode_png(img: np.ndarray) -> bytes:
    """Encode an OpenCV grayscale or BGR image to PNG bytes."""
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else b""


def build_pipeline_strip_png(
    stage_images: dict[str, np.ndarray],
    stage_specs: list[tuple[str, str, str]],
) -> bytes:
    """Combine pipeline stages into a single horizontal PNG strip for download."""
    target_h = 300
    panels: list[np.ndarray] = []
    for key, title, _ in stage_specs:
        img = stage_images.get(key)
        if img is None:
            continue
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
        h, w = bgr.shape[:2]
        target_w = max(1, int(round(w * target_h / float(h))))
        resized = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        header = np.full((34, target_w, 3), 24, dtype=np.uint8)
        cv2.putText(
            header,
            title,
            (8, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        panels.append(np.vstack([header, resized]))

    if not panels:
        return b""

    spacer = np.full((target_h + 34, 8, 3), 245, dtype=np.uint8)
    combined: list[np.ndarray] = []
    for idx, panel in enumerate(panels):
        if idx > 0:
            combined.append(spacer)
        combined.append(panel)
    strip = np.hstack(combined)
    return encode_png(strip)


def compare_with_ground_truth(
    counts: dict[str, int],
    truth_counts: dict[str, int] | None,
) -> tuple[bool | None, str]:
    """Compare predicted counts with ground truth counts."""
    if not truth_counts:
        return None, ""
    is_match = all(int(counts.get(k, 0)) == int(v) for k, v in truth_counts.items())
    truth_str = "; ".join(f"{k}={v}" for k, v in truth_counts.items())
    return is_match, truth_str


# ---------------------------------------------------------------------------
# Tahap 1: Shape Recognition (legacy_tahap1)
# ---------------------------------------------------------------------------


@st.cache_resource
def _load_legacy_shape_classifier() -> Any:
    """Load `legacy_tahap1/classifier.py` without colliding with root `classifier.py`."""
    cls_path = TAHAP1_DIR / "classifier.py"
    if not cls_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("legacy_tahap1_classifier", cls_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ensure_dark_background(binary_img: np.ndarray) -> np.ndarray:
    """Ensure black background (0) and white foreground (255) via border mean."""
    border = np.concatenate(
        [
            binary_img[0, :],
            binary_img[-1, :],
            binary_img[:, 0],
            binary_img[:, -1],
        ]
    )
    if float(np.mean(border)) > 127.0:
        return cv2.bitwise_not(binary_img)
    return binary_img


def _draw_shape_overlay(gray: np.ndarray, objects: list[dict[str, Any]]) -> np.ndarray:
    """Render shape contours, bounding boxes, and readable text labels."""
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for idx, obj in enumerate(objects, start=1):
        label = str(obj.get("label", "tidak_dikenali"))
        color = SHAPE_COLORS.get(label, (0, 0, 255))
        x, y, w, h = obj["bbox"]
        cv2.drawContours(vis, [obj["contour"]], -1, color, 2)
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 1)
        tag = f"#{idx} {label}"
        text_y = max(y - 8, 20)
        cv2.putText(
            vis,
            tag,
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            tag,
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA,
        )
    return vis


@st.cache_data(ttl=30)
def list_shape_samples() -> list[str]:
    """List image filenames inside `legacy_tahap1/dataset/`."""
    if not TAHAP1_DATASET_DIR.is_dir():
        return []
    return [
        p.name
        for p in sorted(TAHAP1_DATASET_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in VALID_EXTS
    ]


@st.cache_data(ttl=60)
def load_shape_ground_truth() -> dict[str, dict[str, int]]:
    """Load ground-truth counts from `legacy_tahap1/dataset/labels.json`."""
    gt_path = TAHAP1_DATASET_DIR / "labels.json"
    if not gt_path.is_file():
        return {}
    try:
        return json.loads(gt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


@st.cache_data(max_entries=24, show_spinner=False)
def run_shape_pipeline_cached(
    img_bytes: bytes,
    config_items: tuple[tuple[str, Any], ...],
) -> dict[str, Any]:
    """Execute Tahap 1 (Shape recognition) pipeline with caching."""
    decoded = decode_image_bytes(img_bytes)
    if decoded is None:
        raise ValueError(
            "Citra tidak dapat didekodekan. Pastikan format PNG, JPG, atau JPEG valid."
        )

    cfg = dict(SHAPE_DEFAULT_CONFIG)
    cfg.update(dict(config_items))

    thresh_val = int(cfg["thresh_val"])
    open_ksize = int(cfg["open_ksize"])
    min_area = float(cfg["min_area"])
    epsilon_ratio = float(cfg["epsilon_ratio"])

    gray = _to_grayscale(decoded)
    _, binary = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
    binary = _ensure_dark_background(binary)

    if open_ksize > 1:
        k = open_ksize if open_ksize % 2 == 1 else open_ksize + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    else:
        cleaned = binary.copy()

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cls_mod = _load_legacy_shape_classifier()
    labels: list[str] = (
        list(getattr(cls_mod, "LABELS", SHAPE_LABELS_FALLBACK))
        if cls_mod is not None
        else list(SHAPE_LABELS_FALLBACK)
    )
    classify_fn = getattr(cls_mod, "classify", None) if cls_mod is not None else None

    raw_feats: list[dict[str, Any]] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue
        perimeter = float(cv2.arcLength(cnt, True))
        if perimeter <= 0.0:
            continue

        approx = cv2.approxPolyDP(cnt, epsilon_ratio * perimeter, True)
        vertices = int(len(approx))

        _, (w_rect, h_rect), _ = cv2.minAreaRect(cnt)
        short_side = min(float(w_rect), float(h_rect))
        long_side = max(float(w_rect), float(h_rect))
        aspect_ratio = float(long_side / short_side) if short_side > 0.0 else 0.0

        circularity = float((4.0 * math.pi * area) / (perimeter * perimeter))
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(area / hull_area) if hull_area > 0.0 else 0.0
        x, y, w, h = cv2.boundingRect(cnt)

        raw_feats.append(
            {
                "contour": cnt,
                "area": area,
                "perimeter": perimeter,
                "vertices": vertices,
                "aspect_ratio": aspect_ratio,
                "circularity": circularity,
                "solidity": solidity,
                "bbox": (int(x), int(y), int(w), int(h)),
            }
        )

    raw_feats.sort(key=lambda item: (item["bbox"][0], item["bbox"][1]))

    counts = {label: 0 for label in labels}
    objects: list[dict[str, Any]] = []
    unrecognized = 0

    for feat in raw_feats:
        predicted = classify_fn(feat) if callable(classify_fn) else None
        obj = dict(feat)
        if predicted in counts:
            obj["label"] = predicted
            counts[predicted] += 1
        else:
            obj["label"] = "tidak_dikenali"
            unrecognized += 1
        objects.append(obj)

    overlay = _draw_shape_overlay(gray, objects)
    body = "; ".join(f"{label}={counts[label]}" for label in labels)
    summary_text = f"Hasil Deteksi Bentuk: {body}"

    return {
        "counts": counts,
        "objects": objects,
        "unrecognized": unrecognized,
        "overlay": overlay,
        "stages": {
            "original": gray,
            "binary": binary,
            "morphology": cleaned,
        },
        "summary_text": summary_text,
    }


def build_shape_feature_table(objects: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a clean DataFrame of geometric descriptors for Tahap 1."""
    rows: list[dict[str, Any]] = []
    for idx, obj in enumerate(objects, start=1):
        rows.append(
            {
                "No": idx,
                "Label": str(obj.get("label", "tidak_dikenali")),
                "Vertices": int(obj.get("vertices", 0)),
                "Circularity": float(obj.get("circularity", 0.0)),
                "Solidity": float(obj.get("solidity", 0.0)),
                "Aspect ratio": float(obj.get("aspect_ratio", 0.0)),
                "Area (px)": float(obj.get("area", 0.0)),
                "Perimeter": float(obj.get("perimeter", 0.0)),
                "BBox (x,y,w,h)": str(obj.get("bbox", (0, 0, 0, 0))),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tahap 2: Object Recognition (root main.py / preprocess.py / features.py)
# ---------------------------------------------------------------------------


def _discover_object_class_labels() -> list[str]:
    """Discover object class labels from `dataset/calibration` subfolders if available."""
    cal_dir = TAHAP2_DATASET_DIR / "calibration"
    preferred_order = ["piring", "tumbler", "gelas", "sendok", "kardus"]
    if cal_dir.is_dir():
        found = sorted(p.name for p in cal_dir.iterdir() if p.is_dir())
        if found:
            ordered = [c for c in preferred_order if c in found]
            extras = [c for c in found if c not in ordered]
            return ordered + extras
    return preferred_order


def has_object_analyze_api() -> tuple[bool, Any]:
    """Check whether `main.analyze()` is available."""
    try:
        main_mod = importlib.import_module("main")
        fn = getattr(main_mod, "analyze", None)
        if callable(fn):
            return True, fn
    except Exception:
        pass
    return False, None


def _draw_mock_object_overlay(
    orig_bgr: np.ndarray, objects: list[dict[str, Any]]
) -> np.ndarray:
    """Fallback overlay if `main.analyze()` is unavailable."""
    vis = orig_bgr.copy()
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    for idx, obj in enumerate(objects, start=1):
        x, y, w, h = obj["bbox"]
        color = (0, 180, 255)
        cv2.drawContours(vis, [obj["contour"]], -1, color, 2)
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 1)
        tag = f"#{idx}"
        text_y = max(y - 8, 20)
        cv2.putText(
            vis, tag, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA
        )
        cv2.putText(
            vis, tag, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA
        )
    return vis


def _mock_object_analyze(img_bgr: np.ndarray, config: dict[str, Any]) -> dict[str, Any]:
    """Contract-compatible fallback when `main.analyze()` is absent."""
    feats, stages = extract_object_features(img_bgr, return_stages=True, config=config)
    labels = _discover_object_class_labels()
    counts = {label: 0 for label in labels}

    objects: list[dict[str, Any]] = []
    for feat in feats:
        item = dict(feat)
        item["label"] = "belum_diklasifikasi"
        objects.append(item)

    overlay = _draw_mock_object_overlay(stages["original"], objects)
    summary_body = "; ".join(f"{label}={counts[label]}" for label in labels)
    return {
        "counts": counts,
        "objects": objects,
        "unrecognized": len(objects),
        "overlay": overlay,
        "stages": stages,
        "summary_text": f"Hasil Deteksi Objek: {summary_body}",
    }


@st.cache_data(ttl=30)
def list_object_samples(group: str) -> list[str]:
    """List relative image paths under `dataset/testing` or `dataset/calibration`."""
    root = TAHAP2_DATASET_DIR / ("calibration" if group == "Kalibrasi" else "testing")
    if not root.is_dir():
        return []
    return [
        p.relative_to(TAHAP2_DATASET_DIR).as_posix()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in VALID_EXTS
    ]


@st.cache_data(ttl=60)
def load_object_ground_truth() -> dict[str, dict[str, Any]]:
    """Load ground-truth entries from `dataset/labels.json`."""
    gt_path = TAHAP2_DATASET_DIR / "labels.json"
    if not gt_path.is_file():
        return {}
    try:
        return json.loads(gt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


@st.cache_data(max_entries=24, show_spinner=False)
def run_object_pipeline_cached(
    img_bytes: bytes,
    config_items: tuple[tuple[str, Any], ...],
    use_main_analyze: bool,
) -> dict[str, Any]:
    """Execute Tahap 2 (Object recognition) pipeline with caching."""
    img = decode_image_bytes(img_bytes)
    if img is None:
        raise ValueError(
            "Citra tidak dapat didekodekan. Pastikan format PNG, JPG, atau JPEG valid."
        )
    cfg = dict(config_items)
    if use_main_analyze:
        _, analyze_fn = has_object_analyze_api()
        if callable(analyze_fn):
            return analyze_fn(img, config=cfg)
    return _mock_object_analyze(img, config=cfg)


def build_object_feature_tables(
    objects: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build main and advanced (Hu Moments & color std) feature tables for Tahap 2."""
    main_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []

    for idx, obj in enumerate(objects, start=1):
        hsv_m = obj.get("color_hsv_mean", (0.0, 0.0, 0.0))
        hsv_s = obj.get("color_hsv_std", (0.0, 0.0, 0.0))
        lab_m = obj.get("color_lab_mean", (0.0, 0.0, 0.0))
        lab_s = obj.get("color_lab_std", (0.0, 0.0, 0.0))
        hu = obj.get("hu_moments", [0.0] * 7)

        main_rows.append(
            {
                "No": idx,
                "Label": str(obj.get("label", "tidak_dikenali")),
                "Area (%)": float(obj.get("area_ratio", 0.0)) * 100.0,
                "Vertices": int(obj.get("vertices", 0)),
                "Aspect ratio": float(obj.get("aspect_ratio", 0.0)),
                "Circularity": float(obj.get("circularity", 0.0)),
                "Solidity": float(obj.get("solidity", 0.0)),
                "Extent": float(obj.get("extent", 0.0)),
                "Eccentricity": float(obj.get("eccentricity", 0.0)),
                "Holes": int(obj.get("holes", 0)),
                "HSV mean": f"({hsv_m[0]:.1f}, {hsv_m[1]:.1f}, {hsv_m[2]:.1f})",
                "Lab mean": f"({lab_m[0]:.1f}, {lab_m[1]:.1f}, {lab_m[2]:.1f})",
                "Area (px)": float(obj.get("area", 0.0)),
                "BBox (x,y,w,h)": str(obj.get("bbox", (0, 0, 0, 0))),
            }
        )

        detail_row: dict[str, Any] = {
            "No": idx,
            "Label": str(obj.get("label", "tidak_dikenali")),
            "Perimeter": float(obj.get("perimeter", 0.0)),
            "Euler": int(obj.get("euler_number", 1)),
            "HSV std": f"({hsv_s[0]:.1f}, {hsv_s[1]:.1f}, {hsv_s[2]:.1f})",
            "Lab std": f"({lab_s[0]:.1f}, {lab_s[1]:.1f}, {lab_s[2]:.1f})",
        }
        for h_i in range(7):
            detail_row[f"Hu{h_i + 1}"] = float(hu[h_i]) if h_i < len(hu) else 0.0
        detail_rows.append(detail_row)

    return pd.DataFrame(main_rows), pd.DataFrame(detail_rows)
