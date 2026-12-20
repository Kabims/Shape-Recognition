"""app.py (Bimantara) - antarmuka interaktif Streamlit untuk pipeline deteksi objek klasik.

Jalankan dengan:
    streamlit run app.py
atau:
    python -m streamlit run app.py

Terhubung langsung ke `main.analyze()` milik Devo sesuai kontrak tim, dengan
fallback mock otomatis sesuai kontrak selama `main.analyze()` belum tersedia.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from features import extract_features, get_default_config

st.set_page_config(
    page_title="Deteksi objek dunia nyata — pipeline klasik",
    page_icon=":material/visibility:",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
VALID_EXTS = {".jpg", ".jpeg", ".png"}
DEFAULT_CFG = get_default_config()

STAGE_SPECS: list[tuple[str, str, str]] = [
    (
        "original",
        "1. Citra asli",
        "Citra masukan setelah normalisasi format dan resize proporsional.",
    ),
    (
        "preprocessed",
        "2. Pra-pemrosesan",
        "Hasil reduksi noise dan penyesuaian kontras sebelum segmentasi.",
    ),
    (
        "segmented",
        "3. Segmentasi (mask biner)",
        "Mask biner awal hasil pemisahan latar dan objek (latar hitam, objek putih).",
    ),
    (
        "morphology",
        "4. Morfologi biner",
        "Mask biner setelah operasi opening dan closing untuk merapikan kontur objek.",
    ),
    (
        "overlay",
        "5. Hasil deteksi akhir",
        "Citra asli dengan overlay kontur, kotak pembatas, dan label tiap objek terdeteksi.",
    ),
]


def _discover_class_labels() -> list[str]:
    """Ambil daftar kelas placeholder dari subfolder dataset/calibration bila ada."""
    cal_dir = DATASET_DIR / "calibration"
    preferred_order = ["piring", "mangkok", "gelas", "sendok", "kardus"]
    if cal_dir.is_dir():
        found = sorted(p.name for p in cal_dir.iterdir() if p.is_dir())
        if found:
            ordered = [c for c in preferred_order if c in found]
            extras = [c for c in found if c not in ordered]
            return ordered + extras
    return ["kelas_1", "kelas_2", "kelas_3", "kelas_4", "kelas_5"]


@st.cache_data(ttl=30)
def _list_dataset_samples(group: str) -> list[str]:
    """Daftar path relatif citra pada folder dataset/calibration atau dataset/testing."""
    root = DATASET_DIR / ("calibration" if group == "Kalibrasi" else "testing")
    if not root.is_dir():
        return []
    files = [
        p.relative_to(DATASET_DIR).as_posix()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in VALID_EXTS
    ]
    return files


def _decode_uploaded_bytes(raw_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)


def _read_image_path(img_path: Path) -> np.ndarray | None:
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if img is None and img_path.is_file():
        raw = np.fromfile(str(img_path), dtype=np.uint8)
        if raw.size > 0:
            img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    return img


def _has_devo_analyze() -> tuple[bool, Any]:
    """Periksa apakah main.analyze() milik Devo sudah tersedia."""
    try:
        main_mod = importlib.import_module("main")
        fn = getattr(main_mod, "analyze", None)
        if callable(fn):
            return True, fn
    except Exception:
        pass
    return False, None


def _draw_mock_overlay(orig_bgr: np.ndarray, objects: list[dict[str, Any]]) -> np.ndarray:
    """Gambar overlay kontur, bbox, dan nomor objek untuk mode pratinjau mock."""
    vis = orig_bgr.copy()
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    for idx, obj in enumerate(objects, start=1):
        cnt = obj["contour"]
        x, y, w, h = obj["bbox"]
        label = str(obj.get("label", "belum_diklasifikasi"))
        color = (0, 200, 90) if label != "belum_diklasifikasi" else (0, 180, 255)
        cv2.drawContours(vis, [cnt], -1, color, 2)
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 1)
        tag = f"#{idx}" if label == "belum_diklasifikasi" else f"#{idx} {label}"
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


def _mock_analyze(img_bgr: np.ndarray, config: dict[str, Any]) -> dict[str, Any]:
    """Mock adapter sesuai kontrak main.analyze() sebelum modul Devo terpasang."""
    feats, stages = extract_features(img_bgr, return_stages=True, config=config)
    labels = _discover_class_labels()
    counts = {label: 0 for label in labels}

    objects: list[dict[str, Any]] = []
    for f in feats:
        item = dict(f)
        item["label"] = "belum_diklasifikasi"
        objects.append(item)

    overlay = _draw_mock_overlay(stages["original"], objects)
    summary_body = "; ".join(f"{label}={counts[label]}" for label in labels)
    summary_text = f"Hasil Deteksi Objek: {summary_body}"

    return {
        "counts": counts,
        "objects": objects,
        "unrecognized": len(objects),
        "overlay": overlay,
        "stages": stages,
        "summary_text": summary_text,
    }


@st.cache_data(max_entries=24, show_spinner=False)
def _run_pipeline_cached(
    img_bytes: bytes,
    config_items: tuple[tuple[str, Any], ...],
    use_main_analyze: bool,
) -> dict[str, Any]:
    """Jalankan pipeline (main.analyze atau mock kontrak) dengan caching hasil."""
    img = _decode_uploaded_bytes(img_bytes)
    if img is None:
        raise ValueError("Citra tidak dapat didekodekan. Pastikan format PNG, JPG, atau JPEG valid.")

    cfg = dict(config_items)
    if use_main_analyze:
        _, analyze_fn = _has_devo_analyze()
        if callable(analyze_fn):
            return analyze_fn(img, config=cfg)

    return _mock_analyze(img, config=cfg)


def _to_display_rgb(img: np.ndarray) -> np.ndarray:
    """Konversi array OpenCV BGR/grayscale menjadi format tampilan st.image."""
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    return img


def _build_pipeline_strip_png(stage_images: dict[str, np.ndarray]) -> bytes:
    """Susun 5 tahapan pipeline menjadi satu gambar PNG horizontal untuk diunduh."""
    target_h = 300
    panels: list[np.ndarray] = []
    for key, title, _ in STAGE_SPECS:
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
    ok, buf = cv2.imencode(".png", strip)
    return buf.tobytes() if ok else b""


def _build_feature_tables(objects: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bangun DataFrame fitur utama dan DataFrame detail (Hu Moments & std warna)."""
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
                "BBox (x,y,w,h)": str(obj.get("bbox", (0, 0, 0, 0))),
                "Area (px)": float(obj.get("area", 0.0)),
                "Area (%)": float(obj.get("area_ratio", 0.0)) * 100.0,
                "Vertices": int(obj.get("vertices", 0)),
                "Aspect ratio": float(obj.get("aspect_ratio", 0.0)),
                "Circularity": float(obj.get("circularity", 0.0)),
                "Solidity": float(obj.get("solidity", 0.0)),
                "Extent": float(obj.get("extent", 0.0)),
                "Eccentricity": float(obj.get("eccentricity", 0.0)),
                "Holes": int(obj.get("holes", 0)),
                "Euler": int(obj.get("euler_number", 1)),
                "HSV mean": f"({hsv_m[0]:.1f}, {hsv_m[1]:.1f}, {hsv_m[2]:.1f})",
                "Lab mean": f"({lab_m[0]:.1f}, {lab_m[1]:.1f}, {lab_m[2]:.1f})",
            }
        )

        detail_row: dict[str, Any] = {
            "No": idx,
            "Label": str(obj.get("label", "tidak_dikenali")),
            "Perimeter": float(obj.get("perimeter", 0.0)),
            "HSV std": f"({hsv_s[0]:.1f}, {hsv_s[1]:.1f}, {hsv_s[2]:.1f})",
            "Lab std": f"({lab_s[0]:.1f}, {lab_s[1]:.1f}, {lab_s[2]:.1f})",
        }
        for h_i in range(7):
            detail_row[f"Hu{h_i + 1}"] = float(hu[h_i]) if h_i < len(hu) else 0.0
        detail_rows.append(detail_row)

    return pd.DataFrame(main_rows), pd.DataFrame(detail_rows)


# --- Inisialisasi Session State untuk parameter konfigurasi (satu sumber tunggal) ---
PARAM_KEYS: tuple[str, ...] = (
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


def _init_param_state() -> None:
    for param in PARAM_KEYS:
        st.session_state.setdefault(f"cfg_{param}", DEFAULT_CFG[param])


def _reset_param_state() -> None:
    for param in PARAM_KEYS:
        st.session_state[f"cfg_{param}"] = DEFAULT_CFG[param]


_init_param_state()

# --- Header utama ---
has_devo_api, _ = _has_devo_analyze()

st.title("Deteksi objek dunia nyata", icon=":material/visibility:")
with st.container(horizontal=True, vertical_alignment="center"):
    st.caption("Pipeline pengolahan citra klasik (OpenCV + NumPy, tanpa Machine Learning).")
    if has_devo_api:
        st.badge("Terhubung ke main.analyze()", icon=":material/check_circle:", color="green")
    else:
        st.badge("Mode pratinjau (mock main.analyze)", icon=":material/build:", color="orange")

# --- Sidebar: pemilihan sumber citra & eksperimen parameter live ---
with st.sidebar:
    st.subheader("Sumber citra", icon=":material/image:")
    source_mode = st.segmented_control(
        "Pilih sumber masukan citra",
        options=["Sampel dataset", "Unggah gambar"],
        default="Sampel dataset",
        key="input_source_mode",
        width="stretch",
    )
    if source_mode is None:
        source_mode = "Sampel dataset"

    selected_image_bytes: bytes | None = None
    selected_image_name: str = ""

    if source_mode == "Sampel dataset":
        dataset_group = st.segmented_control(
            "Kelompok dataset",
            options=["Uji", "Kalibrasi"],
            default="Uji",
            key="dataset_group",
            width="stretch",
        )
        if dataset_group is None:
            dataset_group = "Uji"

        sample_files = _list_dataset_samples(dataset_group)
        if sample_files:
            chosen_rel = st.selectbox(
                "Pilih sampel citra",
                options=sample_files,
                key=f"sample_select_{dataset_group.lower()}",
            )
            if chosen_rel:
                full_path = DATASET_DIR / chosen_rel
                if full_path.is_file():
                    selected_image_bytes = full_path.read_bytes()
                    selected_image_name = chosen_rel
        else:
            st.warning(
                f"Tidak ditemukan berkas citra pada folder dataset/{'testing' if dataset_group == 'Uji' else 'calibration'}.",
                icon=":material/warning:",
            )
    else:
        uploaded = st.file_uploader(
            "Unggah file citra (.png, .jpg, .jpeg)",
            type=["png", "jpg", "jpeg"],
            key="uploaded_image_file",
        )
        if uploaded is not None:
            selected_image_bytes = uploaded.getvalue()
            selected_image_name = uploaded.name

    st.space("small")
    st.subheader("Parameter pipeline", icon=":material/tune:")
    st.button(
        "Reset ke default kalibrasi",
        icon=":material/restart_alt:",
        on_click=_reset_param_state,
        key="reset_params_btn",
        width="stretch",
    )

    seg_method = st.selectbox(
        "Metode segmentasi",
        options=["auto", "lab_distance", "otsu", "adaptive"],
        key="cfg_seg_method",
    )

    with st.expander("Pra-pemrosesan", icon=":material/blur_on:", expanded=False):
        st.slider(
            "Batas sisi terpanjang resize (px)",
            min_value=300,
            max_value=1600,
            step=50,
            key="cfg_max_side",
        )
        st.selectbox(
            "Metode blur reduksi noise",
            options=["gaussian", "median", "bilateral"],
            key="cfg_blur_method",
        )
        st.select_slider(
            "Ukuran kernel blur",
            options=[1, 3, 5, 7, 9, 11],
            key="cfg_blur_ksize",
        )
        st.toggle("Aktifkan CLAHE pada luminansi", key="cfg_use_clahe")

    with st.expander("Segmentasi", icon=":material/contrast:", expanded=False):
        if seg_method in ("auto", "lab_distance"):
            st.toggle(
                "Redaman bayangan adaptif (latar berwarna)",
                key="cfg_auto_shadow_suppression",
            )
            st.slider(
                "Bobot luminansi L (lab_weight_l)",
                min_value=0.0,
                max_value=1.0,
                step=0.02,
                key="cfg_lab_weight_l",
            )
            st.slider(
                "Batas minimum jarak Lab (min_lab_dist)",
                min_value=4.0,
                max_value=30.0,
                step=0.5,
                key="cfg_min_lab_dist",
            )
        if seg_method == "adaptive":
            st.select_slider(
                "Ukuran blok adaptive threshold",
                options=[11, 21, 31, 41, 51, 61, 71, 81, 91],
                key="cfg_adaptive_block_size",
            )
            st.slider(
                "Konstanta C adaptive",
                min_value=-10.0,
                max_value=25.0,
                step=0.5,
                key="cfg_adaptive_c",
            )
        st.slider(
            "Pergeseran ambang (thresh_offset)",
            min_value=-15.0,
            max_value=15.0,
            step=0.5,
            key="cfg_thresh_offset",
        )

    with st.expander("Morfologi & filter kontur", icon=":material/auto_fix_high:", expanded=True):
        st.selectbox(
            "Bentuk structuring element",
            options=["ellipse", "rect"],
            key="cfg_morph_shape",
        )
        st.select_slider(
            "Kernel opening (buang noise)",
            options=[1, 3, 5, 7, 9],
            key="cfg_open_ksize",
        )
        st.select_slider(
            "Kernel closing (tutup celah)",
            options=[1, 3, 5, 7, 9, 11],
            key="cfg_close_ksize",
        )
        st.slider(
            "Rasio area minimum objek (min_area_ratio)",
            min_value=0.0002,
            max_value=0.02,
            step=0.0002,
            format="%.4f",
            key="cfg_min_area_ratio",
        )
        st.slider(
            "Rasio epsilon poligon (epsilon_ratio)",
            min_value=0.005,
            max_value=0.06,
            step=0.005,
            format="%.3f",
            key="cfg_epsilon_ratio",
        )

# --- Susun dict config aktif dari session state ---
active_config: dict[str, Any] = {
    param: st.session_state[f"cfg_{param}"] for param in PARAM_KEYS
}
is_modified = any(active_config[p] != DEFAULT_CFG[p] for p in PARAM_KEYS)

# --- Konten utama ---
if not has_devo_api:
    st.info(
        "Fungsi `main.analyze()` dari modul klasifikasi belum tersedia pada repo lokal ini. "
        "Aplikasi otomatis menjalankan pratinjau kontrak memakai `preprocess.py` dan `features.py` "
        "sehingga tahapan pipeline dan seluruh deskriptor fitur tetap dapat diverifikasi.",
        title="Mode pratinjau kontrak aktif",
        icon=":material/info:",
    )

if selected_image_bytes is None:
    with st.container(border=True):
        st.subheader("Belum ada citra dipilih", icon=":material/add_photo_alternate:")
        st.write(
            "Pilih salah satu sampel pada sidebar atau unggah berkas gambar "
            "berformat PNG, JPG, atau JPEG untuk memulai analisis pipeline."
        )
    st.stop()

# Jalankan analisis pipeline
try:
    config_tuple = tuple(sorted(active_config.items()))
    result = _run_pipeline_cached(
        selected_image_bytes,
        config_tuple,
        use_main_analyze=has_devo_api,
    )
except Exception as exc:
    st.error(
        f"Gagal memproses citra `{selected_image_name}`: {exc}",
        title="Kesalahan pemrosesan citra",
        icon=":material/error:",
    )
    st.stop()

counts: dict[str, int] = dict(result.get("counts", {}))
objects: list[dict[str, Any]] = list(result.get("objects", []))
unrecognized: int = int(result.get("unrecognized", 0))
overlay_img: np.ndarray = result["overlay"]
stages_dict: dict[str, np.ndarray] = dict(result.get("stages", {}))
summary_text: str = str(result.get("summary_text", ""))

stage_bundle: dict[str, np.ndarray] = {**stages_dict, "overlay": overlay_img}

# --- Bagian 1: Ringkasan standar & metrik per kelas ---
with st.container(border=True):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Ringkasan hasil deteksi", icon=":material/fact_check:")
        if is_modified:
            st.badge("Parameter diubah dari default", icon=":material/tune:", color="blue")
        else:
            st.badge("Konfigurasi default", icon=":material/check:", color="gray")

    orig_shape = stages_dict["original"].shape
    st.caption(
        f"Berkas: `{selected_image_name}` | Resolusi pemrosesan: `{orig_shape[1]}×{orig_shape[0]} px` | "
        f"Total kontur terdeteksi: `{len(objects)}`"
    )
    st.code(summary_text, language="text")

    metric_items: list[tuple[str, int]] = [
        ("Total terdeteksi", len(objects)),
        *[(cls_name.capitalize(), int(cnt)) for cls_name, cnt in counts.items()],
        ("Tidak dikenali", unrecognized),
    ]
    with st.grid("auto", min_column_width=130):
        for m_label, m_val in metric_items:
            st.metric(label=m_label, value=m_val, border=True)

# --- Bagian 2: Visualisasi tahapan pipeline ---
st.subheader("Visualisasi tahapan pipeline", icon=":material/layers:")

with st.container(horizontal=True, vertical_alignment="center"):
    view_mode = st.segmented_control(
        "Mode tampilan tahapan pipeline",
        options=["Semua tahapan (grid)", "Per tahap (diperbesar)", "Perbandingan asli vs hasil"],
        default="Semua tahapan (grid)",
        label_visibility="collapsed",
        key="pipeline_view_mode",
    )
    if view_mode is None:
        view_mode = "Semua tahapan (grid)"

    strip_png = _build_pipeline_strip_png(stage_bundle)
    if strip_png:
        stem = Path(selected_image_name).stem or "citra"
        st.download_button(
            "Unduh strip pipeline (PNG)",
            data=strip_png,
            file_name=f"{stem}_pipeline.png",
            mime="image/png",
            icon=":material/download:",
            key="download_pipeline_btn",
        )

if view_mode == "Semua tahapan (grid)":
    top_cols = st.columns(3, border=True)
    for col, (s_key, s_title, s_desc) in zip(top_cols, STAGE_SPECS[:3]):
        with col:
            st.markdown(f"**{s_title}**")
            st.image(
                _to_display_rgb(stage_bundle[s_key]),
                caption=s_desc,
                alt=f"{s_title} untuk {selected_image_name}: {s_desc}",
                width="stretch",
            )

    bottom_cols = st.columns(2, border=True)
    for col, (s_key, s_title, s_desc) in zip(bottom_cols, STAGE_SPECS[3:]):
        with col:
            st.markdown(f"**{s_title}**")
            st.image(
                _to_display_rgb(stage_bundle[s_key]),
                caption=s_desc,
                alt=f"{s_title} untuk {selected_image_name}: {s_desc}",
                width="stretch",
            )

elif view_mode == "Per tahap (diperbesar)":
    stage_tabs = st.tabs([spec[1] for spec in STAGE_SPECS], on_change="rerun")
    for tab, (s_key, s_title, s_desc) in zip(stage_tabs, STAGE_SPECS):
        with tab:
            if tab.open:
                st.caption(s_desc)
                st.image(
                    _to_display_rgb(stage_bundle[s_key]),
                    alt=f"Tampilan diperbesar {s_title} pada {selected_image_name}: {s_desc}",
                    width="stretch",
                )

else:
    comp_left, comp_right = st.columns(2, border=True)
    with comp_left:
        st.markdown("**1. Citra asli**")
        st.image(
            _to_display_rgb(stage_bundle["original"]),
            caption="Citra masukan sebelum pemrosesan segmentasi.",
            alt=f"Citra asli {selected_image_name} sebelum deteksi objek",
            width="stretch",
        )
    with comp_right:
        st.markdown("**5. Hasil deteksi akhir (overlay)**")
        st.image(
            _to_display_rgb(stage_bundle["overlay"]),
            caption=f"Kontur dan label untuk {len(objects)} objek terdeteksi.",
            alt=f"Hasil overlay deteksi {len(objects)} objek pada {selected_image_name}",
            width="stretch",
        )

# --- Bagian 3: Tabel interaktif fitur objek ---
st.subheader("Tabel fitur objek terdeteksi", icon=":material/table_chart:")

if not objects:
    st.warning(
        "Tidak ada kontur objek yang memenuhi kriteria area minimum pada konfigurasi saat ini. "
        "Coba turunkan `min_area_ratio` atau sesuaikan metode/ambang segmentasi di sidebar.",
        title="Objek tidak terdeteksi",
        icon=":material/search_off:",
    )
else:
    main_df, detail_df = _build_feature_tables(objects)

    st.dataframe(
        main_df,
        hide_index=True,
        alt=f"Tabel fitur geometri, morfologi, dan warna untuk {len(objects)} objek pada {selected_image_name}",
        column_config={
            "No": st.column_config.NumberColumn("No", format="%d", pinned=True),
            "Label": st.column_config.TextColumn("Label", pinned=True),
            "Area (px)": st.column_config.NumberColumn("Area (px)", format="%.1f"),
            "Area (%)": st.column_config.NumberColumn("Area (%)", format="%.2f%%"),
            "Vertices": st.column_config.NumberColumn("Vertices", format="%d"),
            "Aspect ratio": st.column_config.NumberColumn("Aspect ratio", format="%.2f"),
            "Circularity": st.column_config.NumberColumn("Circularity", format="%.3f"),
            "Solidity": st.column_config.NumberColumn("Solidity", format="%.3f"),
            "Extent": st.column_config.NumberColumn("Extent", format="%.3f"),
            "Eccentricity": st.column_config.NumberColumn("Eccentricity", format="%.3f"),
            "Holes": st.column_config.NumberColumn("Holes", format="%d"),
            "Euler": st.column_config.NumberColumn("Euler", format="%d"),
        },
    )

    show_detail = st.toggle(
        "Tampilkan deskriptor lanjutan (Hu Moments 1–7, perimeter, dan std warna)",
        key="show_advanced_features",
    )
    if show_detail:
        st.dataframe(
            detail_df,
            hide_index=True,
            alt=f"Tabel Hu Moments dan standar deviasi warna untuk {len(objects)} objek pada {selected_image_name}",
            column_config={
                "No": st.column_config.NumberColumn("No", format="%d", pinned=True),
                "Label": st.column_config.TextColumn("Label", pinned=True),
                "Perimeter": st.column_config.NumberColumn("Perimeter", format="%.1f"),
                **{
                    f"Hu{i}": st.column_config.NumberColumn(f"Hu{i}", format="%.3f")
                    for i in range(1, 8)
                },
            },
        )
