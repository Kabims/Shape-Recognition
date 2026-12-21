"""Tahap 2: Object recognition — deteksi 5 objek dunia nyata (tanpa ML)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from utils.pipelines import (
    OBJECT_DEFAULT_CONFIG,
    OBJECT_PARAM_KEYS,
    OBJECT_STAGE_SPECS,
    TAHAP2_DATASET_DIR,
    build_object_feature_tables,
    build_pipeline_strip_png,
    compare_with_ground_truth,
    encode_png,
    has_object_analyze_api,
    list_object_samples,
    load_object_ground_truth,
    run_object_pipeline_cached,
    to_display_rgb,
)


def _init_obj_params() -> None:
    for param in OBJECT_PARAM_KEYS:
        key = f"obj_cfg_{param}"
        if key not in st.session_state:
            st.session_state[key] = OBJECT_DEFAULT_CONFIG[param]


def _reset_obj_params() -> None:
    for param in OBJECT_PARAM_KEYS:
        st.session_state[f"obj_cfg_{param}"] = OBJECT_DEFAULT_CONFIG[param]


_init_obj_params()
has_devo_api, _ = has_object_analyze_api()

# --- Header ringkas ---
st.title("Object recognition", icon=":material/center_focus_strong:")
st.caption(
    "Tahap 2 · Deteksi 5 objek dunia nyata menggunakan pengolahan citra klasik (OpenCV + NumPy, tanpa ML)."
)

if not has_devo_api:
    st.warning(
        "Fungsi `main.analyze()` tidak ditemukan; menjalankan mode pratinjau memakai `preprocess.py` dan `features.py`.",
        title="Mode pratinjau aktif",
        icon=":material/build:",
    )

# --- Toolbar kontrol ringkas ---
is_modified = any(
    (
        st.session_state[f"obj_cfg_{p}"]
        if st.session_state[f"obj_cfg_{p}"] is not None
        else OBJECT_DEFAULT_CONFIG[p]
    )
    != OBJECT_DEFAULT_CONFIG[p]
    for p in OBJECT_PARAM_KEYS
)
param_label = "Parameter •" if is_modified else "Parameter"

selected_bytes: bytes | None = None
selected_name: str = ""

with st.container(border=True):
    with st.container(horizontal=True, vertical_alignment="center"):
        source_mode = st.segmented_control(
            "Sumber citra objek",
            options=["Uji", "Kalibrasi", "Unggah"],
            default="Uji",
            label_visibility="collapsed",
            key="obj_source_mode",
        )
        if source_mode is None:
            source_mode = "Uji"

        if source_mode in ("Uji", "Kalibrasi"):
            sample_files = list_object_samples(source_mode)
            if sample_files:
                chosen_rel = st.selectbox(
                    "Pilih sampel citra objek",
                    options=sample_files,
                    format_func=lambda p: p.split("/", 1)[-1],
                    label_visibility="collapsed",
                    key=f"obj_sample_{source_mode.lower()}",
                )
                if chosen_rel:
                    full_path = TAHAP2_DATASET_DIR / chosen_rel
                    if full_path.is_file():
                        selected_bytes = full_path.read_bytes()
                        selected_name = chosen_rel
            else:
                folder_name = "testing" if source_mode == "Uji" else "calibration"
                st.caption(f"Folder `dataset/{folder_name}/` kosong.")

        with st.popover(param_label, icon=":material/tune:", key="obj_param_popover"):
            p_seg, p_pre, p_morph = st.tabs(["Segmentasi", "Pra-proses", "Morfologi"])

            with p_seg:
                seg_method = st.selectbox(
                    "Metode segmentasi",
                    options=["auto", "lab_distance", "otsu", "adaptive"],
                    key="obj_cfg_seg_method",
                )
                if seg_method in ("auto", "lab_distance"):
                    st.toggle(
                        "Redaman bayangan adaptif",
                        key="obj_cfg_auto_shadow_suppression",
                    )
                    st.slider(
                        "Bobot luminansi L",
                        min_value=0.0,
                        max_value=1.0,
                        step=0.02,
                        key="obj_cfg_lab_weight_l",
                    )
                    st.slider(
                        "Jarak minimum Lab",
                        min_value=4.0,
                        max_value=30.0,
                        step=0.5,
                        key="obj_cfg_min_lab_dist",
                    )
                if seg_method == "adaptive":
                    st.select_slider(
                        "Ukuran blok adaptive",
                        options=[11, 21, 31, 41, 51, 61, 71, 81, 91],
                        key="obj_cfg_adaptive_block_size",
                    )
                    st.slider(
                        "Konstanta C adaptive",
                        min_value=-10.0,
                        max_value=25.0,
                        step=0.5,
                        key="obj_cfg_adaptive_c",
                    )
                st.slider(
                    "Pergeseran ambang",
                    min_value=-15.0,
                    max_value=15.0,
                    step=0.5,
                    key="obj_cfg_thresh_offset",
                )

            with p_pre:
                st.slider(
                    "Batas sisi resize (px)",
                    min_value=300,
                    max_value=1600,
                    step=50,
                    key="obj_cfg_max_side",
                )
                st.segmented_control(
                    "Metode blur",
                    options=["gaussian", "median", "bilateral"],
                    key="obj_cfg_blur_method",
                    width="stretch",
                )
                st.select_slider(
                    "Ukuran kernel blur",
                    options=[1, 3, 5, 7, 9, 11],
                    key="obj_cfg_blur_ksize",
                )
                st.toggle("Aktifkan CLAHE", key="obj_cfg_use_clahe")

            with p_morph:
                st.segmented_control(
                    "Bentuk kernel morfologi",
                    options=["ellipse", "rect"],
                    key="obj_cfg_morph_shape",
                    width="stretch",
                )
                st.select_slider(
                    "Kernel opening",
                    options=[1, 3, 5, 7, 9],
                    key="obj_cfg_open_ksize",
                )
                st.select_slider(
                    "Kernel closing",
                    options=[1, 3, 5, 7, 9, 11],
                    key="obj_cfg_close_ksize",
                )
                st.slider(
                    "Rasio area minimum",
                    min_value=0.0002,
                    max_value=0.02,
                    step=0.0002,
                    format="%.4f",
                    key="obj_cfg_min_area_ratio",
                )
                st.slider(
                    "Rasio epsilon poligon",
                    min_value=0.005,
                    max_value=0.06,
                    step=0.005,
                    format="%.3f",
                    key="obj_cfg_epsilon_ratio",
                )

            st.button(
                "Reset default",
                icon=":material/restart_alt:",
                on_click=_reset_obj_params,
                key="obj_reset_params_btn",
                width="stretch",
            )

    if source_mode == "Unggah":
        uploaded = st.file_uploader(
            "Unggah citra objek (.png, .jpg, .jpeg)",
            type=["png", "jpg", "jpeg"],
            label_visibility="collapsed",
            key="obj_uploaded_file",
        )
        if uploaded is not None:
            selected_bytes = uploaded.getvalue()
            selected_name = uploaded.name

if selected_bytes is None:
    with st.container(border=True):
        st.subheader("Belum ada citra dipilih", icon=":material/add_photo_alternate:")
        st.write(
            "Pilih salah satu sampel uji/kalibrasi atau unggah gambar berformat PNG, JPG, atau JPEG."
        )
    st.stop()

# --- Susun konfigurasi aktif (amankan segmented_control bila diklik ulang) ---
active_config: dict[str, Any] = {}
for param in OBJECT_PARAM_KEYS:
    val = st.session_state[f"obj_cfg_{param}"]
    active_config[param] = OBJECT_DEFAULT_CONFIG[param] if val is None else val
is_modified = any(active_config[p] != OBJECT_DEFAULT_CONFIG[p] for p in OBJECT_PARAM_KEYS)

# --- Jalankan pipeline Tahap 2 ---
try:
    result = run_object_pipeline_cached(
        selected_bytes,
        tuple(sorted(active_config.items())),
        use_main_analyze=has_devo_api,
    )
except Exception as exc:
    st.error(
        f"Gagal memproses citra `{selected_name}`: {exc}",
        title="Kesalahan pemrosesan citra",
        icon=":material/error:",
    )
    st.stop()

counts: dict[str, int] = dict(result.get("counts", {}))
objects: list[dict[str, Any]] = list(result.get("objects", []))
unrecognized: int = int(result.get("unrecognized", 0))
overlay_img = result["overlay"]
stages_dict: dict[str, Any] = dict(result.get("stages", {}))
summary_text: str = str(result.get("summary_text", ""))
stage_bundle = {**stages_dict, "overlay": overlay_img}

# Cek kecocokan terhadap ground truth jika berasal dari dataset uji
gt_entry = load_object_ground_truth().get(selected_name) if source_mode == "Uji" else None
gt_counts = gt_entry.get("counts") if isinstance(gt_entry, dict) else None
gt_match, gt_summary = compare_with_ground_truth(counts, gt_counts)

# --- Ringkasan hasil yang ringkas ---
orig_h, orig_w = stages_dict["original"].shape[:2]
with st.container(horizontal=True, vertical_alignment="center"):
    st.caption(f"`{selected_name}` · {orig_w}×{orig_h} px · {len(objects)} kontur")
    if gt_match is True:
        st.badge("Cocok ground truth", icon=":material/verified:", color="green")
    elif gt_match is False:
        st.badge("Beda ground truth", icon=":material/warning:", color="orange")
    if unrecognized > 0:
        st.badge(f"{unrecognized} tidak dikenali", icon=":material/help:", color="orange")
    if is_modified:
        st.badge("Parameter diubah", icon=":material/tune:", color="blue")

metric_items: list[tuple[str, int]] = [
    ("Total", len(objects)),
    *[(cls_name.capitalize(), int(cnt)) for cls_name, cnt in counts.items()],
]
with st.grid("auto", min_column_width=105, gap="small"):
    for m_label, m_val in metric_items:
        st.metric(label=m_label, value=m_val, border=True)

st.code(summary_text, language=None)
if gt_match is False and gt_summary:
    st.caption(f"Ground truth: `{gt_summary}`")

# --- Area utama bertab (ringkas tanpa scroll panjang) ---
tab_result, tab_stages, tab_features = st.tabs(
    [
        ":material/compare: Hasil",
        ":material/layers: Tahapan pipeline",
        ":material/table_chart: Fitur objek",
    ],
    key="obj_view_tabs",
    on_change="rerun",
)

stem = Path(selected_name).stem or "citra"

with tab_result:
    if tab_result.open:
        col_orig, col_res = st.columns(2, border=True)
        with col_orig:
            st.markdown("**Citra asli**")
            st.image(
                to_display_rgb(stage_bundle["original"]),
                alt=f"Citra masukan {selected_name} sebelum deteksi objek",
                width="stretch",
            )
        with col_res:
            st.markdown("**Hasil deteksi**")
            st.image(
                to_display_rgb(stage_bundle["overlay"]),
                alt=f"Hasil deteksi {len(objects)} objek dunia nyata pada {selected_name} dengan overlay kontur dan label",
                width="stretch",
            )

        with st.container(horizontal=True, vertical_alignment="center"):
            overlay_png = encode_png(overlay_img)
            if overlay_png:
                st.download_button(
                    "Unduh hasil (PNG)",
                    data=overlay_png,
                    file_name=f"{stem}_hasil.png",
                    mime="image/png",
                    icon=":material/download:",
                    key="obj_download_overlay_btn",
                )
            strip_png = build_pipeline_strip_png(stage_bundle, OBJECT_STAGE_SPECS)
            if strip_png:
                st.download_button(
                    "Unduh strip pipeline (PNG)",
                    data=strip_png,
                    file_name=f"{stem}_pipeline.png",
                    mime="image/png",
                    icon=":material/layers:",
                    key="obj_download_strip_btn",
                )

with tab_stages:
    if tab_stages.open:
        top_cols = st.columns(3, border=True)
        for col, (s_key, s_title, s_desc) in zip(top_cols, OBJECT_STAGE_SPECS[:3]):
            with col:
                st.markdown(f"**{s_title}**")
                st.image(
                    to_display_rgb(stage_bundle[s_key]),
                    caption=s_desc,
                    alt=f"Tahap {s_title} untuk citra {selected_name}",
                    width="stretch",
                )

        bottom_cols = st.columns(2, border=True)
        for col, (s_key, s_title, s_desc) in zip(bottom_cols, OBJECT_STAGE_SPECS[3:]):
            with col:
                st.markdown(f"**{s_title}**")
                st.image(
                    to_display_rgb(stage_bundle[s_key]),
                    caption=s_desc,
                    alt=f"Tahap {s_title} untuk citra {selected_name}",
                    width="stretch",
                )

with tab_features:
    if tab_features.open:
        if not objects:
            st.warning(
                "Tidak ada kontur objek yang memenuhi kriteria area minimum. "
                "Coba sesuaikan metode segmentasi atau rasio area minimum di menu Parameter.",
                title="Objek tidak terdeteksi",
                icon=":material/search_off:",
            )
        else:
            main_df, detail_df = build_object_feature_tables(objects)
            st.dataframe(
                main_df,
                hide_index=True,
                alt=f"Tabel fitur geometri dan warna untuk {len(objects)} objek pada {selected_name}",
                column_config={
                    "No": st.column_config.NumberColumn("No", format="%d", pinned=True),
                    "Label": st.column_config.TextColumn("Label", pinned=True),
                    "Area (%)": st.column_config.NumberColumn("Area (%)", format="%.2f%%"),
                    "Vertices": st.column_config.NumberColumn("Vertices", format="%d"),
                    "Aspect ratio": st.column_config.NumberColumn("Aspect ratio", format="%.2f"),
                    "Circularity": st.column_config.NumberColumn("Circularity", format="%.3f"),
                    "Solidity": st.column_config.NumberColumn("Solidity", format="%.3f"),
                    "Extent": st.column_config.NumberColumn("Extent", format="%.3f"),
                    "Eccentricity": st.column_config.NumberColumn("Eccentricity", format="%.3f"),
                    "Holes": st.column_config.NumberColumn("Holes", format="%d"),
                    "Area (px)": st.column_config.NumberColumn("Area (px)", format="%.1f"),
                },
            )

            show_detail = st.toggle(
                "Tampilkan deskriptor lanjutan (Hu Moments & std warna)",
                key="obj_show_advanced_features",
            )
            if show_detail:
                st.dataframe(
                    detail_df,
                    hide_index=True,
                    alt=f"Tabel Hu Moments dan standar deviasi warna untuk {len(objects)} objek pada {selected_name}",
                    column_config={
                        "No": st.column_config.NumberColumn("No", format="%d", pinned=True),
                        "Label": st.column_config.TextColumn("Label", pinned=True),
                        "Perimeter": st.column_config.NumberColumn("Perimeter", format="%.1f"),
                        "Euler": st.column_config.NumberColumn("Euler", format="%d"),
                        **{
                            f"Hu{i}": st.column_config.NumberColumn(f"Hu{i}", format="%.3f")
                            for i in range(1, 8)
                        },
                    },
                )
