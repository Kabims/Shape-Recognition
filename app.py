"""app.py - antarmuka interaktif Streamlit untuk pipeline pengolahan citra klasik.

Mencakup dua tahap:
- Tahap 1: Shape recognition (deteksi 5 bentuk geometri dasar)
- Tahap 2: Object recognition (deteksi 5 objek dunia nyata)

Jalankan dengan:
    streamlit run app.py
atau:
    python -m streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_icon=":material/visibility:",
    layout="wide",
)

page = st.navigation(
    [
        st.Page(
            "app_pages/shape_recognition.py",
            title="Tahap 1 · Shape recognition",
            url_path="shape-recognition",
            icon=":material/shapes:",
            help=(
                "Tahap 1: deteksi 5 bentuk geometri dasar (lingkaran, segitiga, kotak, "
                "bintang, segilima) dari citra biner menggunakan pengolahan citra klasik."
            ),
            default=True,
        ),
        st.Page(
            "app_pages/object_recognition.py",
            title="Tahap 2 · Object recognition",
            url_path="object-recognition",
            icon=":material/center_focus_strong:",
            help=(
                "Tahap 2: deteksi 5 objek dunia nyata (piring, mangkok, gelas, sendok, "
                "kardus) menggunakan segmentasi CIE Lab, morfologi, dan fitur klasik."
            ),
        ),
    ],
    position="top",
)

page.run()
