"""Placeholder app. Pemilik: Hans (S5). Jalankan: streamlit run app/streamlit_app.py"""
import json
from pathlib import Path

import streamlit as st

st.title("Identification of Plant Leaf Diseases")
best = Path(__file__).resolve().parents[1] / "results" / "best.json"
if best.exists():
    st.caption("Model terpilih (results/best.json)")
    st.dataframe(json.loads(best.read_text()))
st.file_uploader("Unggah foto daun", type=["jpg", "jpeg", "png"])
# TODO (Hans): muat ensemble terbaik -> top-3 + probabilitas -> overlay Grad-CAM (dari S4) -> info penyakit
#              confidence rendah -> tampilkan "tidak yakin"
