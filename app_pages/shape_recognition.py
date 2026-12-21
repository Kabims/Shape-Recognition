"""Tahap 1: Shape recognition — deteksi 5 bentuk geometri dasar (tanpa ML)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from utils.pipelines import (
    SHAPE_DEFAULT_CONFIG,
    SHAPE_STAGE_SPECS,
    TAHAP1_DATASET_DIR,
    build_pipeline_strip_png,
    build_shape_feature_table,
    compare_with_ground_truth,
    encode_png,
    list_shape_samples,
    load_shape_ground_truth,
    run_shape_pipeline_cached,
    to_display_rgb,
)

SHAPE_PARAM_KEYS: tuple[str, ...] = (
    "thresh_val",
    "open_ksize",
    "min_area",
    "epsilon_ratio",
)


def _init_shape_params() -> None:
    for param in SHAPE_PARAM_KEYS:
        key = f"shape_cfg_{param}"
        if key not in st.session_state:
            st.session_state[key] = SHAPE_DEFAULT_CONFIG[param]


def _reset_shape_params() -> None:
    for param in SHAPE_PARAM_KEYS:
        st.session_state[f"shape_cfg_{param}"] = SHAPE_DEFAULT_CONFIG[param]


_init_shape_params()

# --- Header ringkas ---
st.title("Shape recognition", icon=":material/shapes:")
st.caption("Tahap 1 · Deteksi 5 bentuk geometri dasar dari citra biner (OpenCV + NumPy, tanpa ML).")

# --- Toolbar kontrol ringkas ---
is_modified = any(
    st.session_state[f"shape_cfg_{p}"] != SHAPE_DEFAULT_CONFIG[p] for p in SHAPE_PARAM_KEYS
)
param_label = "Parameter •" if is_modified else "Parameter"

selected_bytes: bytes | None = None
selected_name: str = ""

with st.container(border=True):
    with st.container(horizontal=True, vertical_alignment="center"):
        source_mode = st.segmented_control(
            "Sumber citra bentuk",
            options=["Sampel", "Unggah"],
            default="Sampel",
            label_visibility="collapsed",
            key="shape_source_mode",
        )
        if source_mode is None:
            source_mode = "Sampel"

        if source_mode == "Sampel":
            sample_files = list_shape_samples()
            if sample_files:
                chosen_name = st.selectbox(
                    "Pilih sampel citra bentuk",
                    options=sample_files,
                    label_visibility="collapsed",
                    key="shape_sample_select",
                )
                if chosen_name:
                    full_path = TAHAP1_DATASET_DIR / chosen_name
                    if full_path.is_file():
                        selected_bytes = full_path.read_bytes()
                        selected_name = chosen_name
            else:
                st.caption("Dataset `legacy_tahap1/dataset/` kosong.")

        with st.popover(param_label, icon=":material/tune:", key="shape_param_popover"):
            st.slider(
                "Ambang binarisasi (threshold)",
                min_value=0,
                max_value=255,
                step=1,
                key="shape_cfg_thresh_val",
            )
            st.select_slider(
                "Kernel opening (px)",
                options=[1, 3, 5, 7],
                key="shape_cfg_open_ksize",
            )
            st.slider(
                "Luas minimum kontur (px)",
                min_value=10.0,
                max_value=500.0,
                step=10.0,
                format="%.0f",
                key="shape_cfg_min_area",
            )
            st.slider(
                "Rasio epsilon poligon",
                min_value=0.005,
                max_value=0.06,
                step=0.005,
                format="%.3f",
                key="shape_cfg_epsilon_ratio",
            )
            st.button(
                "Reset default",
                icon=":material/restart_alt:",
                on_click=_reset_shape_params,
                key="shape_reset_params_btn",
                width="stretch",
            )

    if source_mode == "Unggah":
        uploaded = st.file_uploader(
            "Unggah citra bentuk (.png, .jpg, .jpeg)",
            type=["png", "jpg", "jpeg"],
            label_visibility="collapsed",
            key="shape_uploaded_file",
        )
        if uploaded is not None:
            selected_bytes = uploaded.getvalue()
            selected_name = uploaded.name

if selected_bytes is None:
    with st.container(border=True):
        st.subheader("Belum ada citra dipilih", icon=":material/add_photo_alternate:")
        st.write(
            "Pilih salah satu sampel dataset Tahap 1 atau unggah gambar berformat PNG, JPG, atau JPEG."
        )
    st.stop()

# --- Jalankan pipeline Tahap 1 ---
active_config: dict[str, Any] = {
    param: st.session_state[f"shape_cfg_{param}"] for param in SHAPE_PARAM_KEYS
}
is_modified = any(active_config[p] != SHAPE_DEFAULT_CONFIG[p] for p in SHAPE_PARAM_KEYS)

try:
    result = run_shape_pipeline_cached(
        selected_bytes,
        tuple(sorted(active_config.items())),
    )
except Exception as exc:
    st.error(
        f"Gagal memproses citra `{selected_name}`: {exc}",
        title="Kesalahan pemrosesan citra",
        icon=":material/error:",
    )
    st.stop()

counts: dict[str, int] = dict(result["counts"])
objects: list[dict[str, Any]] = list(result["objects"])
unrecognized: int = int(result["unrecognized"])
stages_dict: dict[str, Any] = dict(result["stages"])
overlay_img = result["overlay"]
summary_text: str = str(result["summary_text"])
stage_bundle = {**stages_dict, "overlay": overlay_img}

# Cek kecocokan terhadap ground truth jika berasal dari sampel dataset
gt_map = load_shape_ground_truth() if source_mode == "Sampel" else {}
gt_match, gt_summary = compare_with_ground_truth(counts, gt_map.get(selected_name))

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
    *[(label.capitalize(), int(val)) for label, val in counts.items()],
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
        ":material/table_chart: Fitur bentuk",
    ],
    key="shape_view_tabs",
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
                alt=f"Citra masukan grayscale {selected_name} sebelum deteksi bentuk",
                width="stretch",
            )
        with col_res:
            st.markdown("**Hasil deteksi**")
            st.image(
                to_display_rgb(stage_bundle["overlay"]),
                alt=f"Hasil deteksi {len(objects)} bentuk geometri pada {selected_name} dengan label kontur",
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
                    key="shape_download_overlay_btn",
                )
            strip_png = build_pipeline_strip_png(stage_bundle, SHAPE_STAGE_SPECS)
            if strip_png:
                st.download_button(
                    "Unduh strip pipeline (PNG)",
                    data=strip_png,
                    file_name=f"{stem}_pipeline.png",
                    mime="image/png",
                    icon=":material/layers:",
                    key="shape_download_strip_btn",
                )

with tab_stages:
    if tab_stages.open:
        row1 = st.columns(2, border=True)
        for col, (s_key, s_title, s_desc) in zip(row1, SHAPE_STAGE_SPECS[:2]):
            with col:
                st.markdown(f"**{s_title}**")
                st.image(
                    to_display_rgb(stage_bundle[s_key]),
                    caption=s_desc,
                    alt=f"Tahap {s_title} untuk citra {selected_name}",
                    width="stretch",
                )

        row2 = st.columns(2, border=True)
        for col, (s_key, s_title, s_desc) in zip(row2, SHAPE_STAGE_SPECS[2:]):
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
                "Tidak ada kontur yang memenuhi kriteria luas minimum. "
                "Coba sesuaikan ambang binarisasi atau luas minimum di menu Parameter.",
                title="Bentuk tidak terdeteksi",
                icon=":material/search_off:",
            )
        else:
            feat_df = build_shape_feature_table(objects)
            st.dataframe(
                feat_df,
                hide_index=True,
                alt=f"Tabel fitur geometri untuk {len(objects)} bentuk terdeteksi pada {selected_name}",
                column_config={
                    "No": st.column_config.NumberColumn("No", format="%d", pinned=True),
                    "Label": st.column_config.TextColumn("Label", pinned=True),
                    "Vertices": st.column_config.NumberColumn("Vertices", format="%d"),
                    "Circularity": st.column_config.NumberColumn("Circularity", format="%.3f"),
                    "Solidity": st.column_config.NumberColumn("Solidity", format="%.3f"),
                    "Aspect ratio": st.column_config.NumberColumn("Aspect ratio", format="%.2f"),
                    "Area (px)": st.column_config.NumberColumn("Area (px)", format="%.1f"),
                    "Perimeter": st.column_config.NumberColumn("Perimeter", format="%.1f"),
                },
            )
