"""Identifikasi penyakit daun: ensemble final S5. Pemilik: Hans (S5).

Jalankan dari root repo:  streamlit run app/streamlit_app.py

Mode:
  ENSEMBLE  results/s5/final_ensemble.json ada DAN semua checkpoint anggota bisa dimuat.
  DEMO      selain itu. Probabilitas palsu (deterministik per foto) hanya untuk menguji tampilan.
"""
import io
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

import inference as inf
from disease_info import INFO

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="Identifikasi Penyakit Daun", page_icon="🌿", layout="wide")


@st.cache_data
def class_names():
    from src import data
    return data.classes()


@st.cache_resource(show_spinner="Memuat model ensemble ...")
def load_members(cfg_text):
    cfg = json.loads(cfg_text)
    return inf.load_ensemble(cfg, device="cpu")


# ------------------------------------------------------------------ mode
classes = class_names()
cfg = inf.load_config()
members, mode, reason = None, "DEMO", ""
if cfg is None:
    reason = "results/s5/final_ensemble.json belum ada (notebook S5 belum dijalankan dengan data asli)."
elif cfg.get("dummy"):
    reason = "final_ensemble.json berasal dari data dummy."
else:
    try:
        members = load_members(json.dumps(cfg, sort_keys=True))
        mode = "ENSEMBLE"
    except Exception as e:  # checkpoint belum diunggah, timm belum terpasang, dll.
        reason = f"Model belum bisa dimuat: {e}"

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Pengaturan")
    if mode == "ENSEMBLE":
        st.success(f"Mode ENSEMBLE · {cfg['method']} voting · {len(members)} model")
        for m in cfg["members"]:
            st.caption(f"• {m['family']} ({m['scenario']}) bobot {m.get('weight', 1):.3f}")
    else:
        st.warning("Mode DEMO: prediksi palsu, hanya untuk menguji tampilan.")
        st.caption(reason)
    default_t = float(cfg.get("threshold", 0.5)) if cfg else 0.5
    threshold = st.slider("Ambang 'tidak yakin'", 0.0, 1.0, default_t, 0.01,
                          help="Bila keyakinan tertinggi di bawah ambang ini, app menjawab 'tidak yakin'. "
                               "Nilai awal ditentukan notebook S5 dari data validasi.")
    cfg_tta = cfg.get("tta", "s1x8") if cfg else "s1x8"
    tta_mode = cfg_tta if cfg_tta in ("flip", "s1x8") else "s1x8"
    tta = st.toggle("TTA 8 tampilan (resep S1)", value=cfg_tta not in (False, "none"),
                    help="Rata-rata prediksi dari 8 versi foto (utuh, flip, potongan tengah dan sudut). "
                         "Membantu bila daun kecil di bingkai (foto lapangan, S1: PlantDoc naik); "
                         "pada foto close-up efeknya bisa netral atau sedikit merugikan. Lebih lambat ±8×.")
    show_cam = st.toggle("Tampilkan Grad-CAM", value=True)

# ------------------------------------------------------------------ halaman utama
st.title("🌿 Identifikasi Penyakit Daun")
st.write("Unggah foto **satu daun**. Model mengenali 38 kombinasi tanaman–kondisi dari 14 tanaman "
         "(PlantVillage). Kelas *latar tanpa daun* hanya dipakai sebagai peringatan, tidak pernah jadi jawaban.")
st.caption("Model dilatih dengan foto lab berlatar polos. Pada foto lapangan akurasinya bisa jauh lebih rendah.")

up = st.file_uploader("Foto daun", type=["jpg", "jpeg", "png"])
if up is None:
    st.info("Belum ada foto.")
    st.stop()

raw = up.getvalue()
img = Image.open(io.BytesIO(raw)).convert("RGB")

if mode == "ENSEMBLE":
    prob = inf.predict_image(members, img, method=cfg["method"],
                             temperature=float(cfg.get("temperature", 1.0)), tta=tta_mode if tta else "none")
else:
    prob = inf.demo_probs(raw, len(classes))
res = inf.decide(prob, classes, threshold=threshold)
top1 = res["top"][0]
plant, cond = inf.pretty(top1["label"])

col_img, col_pred = st.columns([1, 1])
with col_img:
    st.image(img, caption="Foto yang diunggah", width="stretch")

with col_pred:
    if res["status"] == "maybe_no_leaf":
        st.warning(f"**Mungkin tidak ada daun di foto** (kelas latar {res['p_background']:.0%}). "
                   "Ini juga sering terjadi pada foto lapangan dengan latar ramai. Kalau memang ada daun, "
                   "coba foto lebih dekat dengan satu daun memenuhi bingkai. Tebakan daun terkuat tetap ditampilkan di bawah.")
    elif res["status"] == "uncertain":
        st.warning(f"**Tidak yakin.** Tebakan terkuat hanya {top1['prob']:.0%} "
                   f"(di bawah ambang {threshold:.0%}). Coba foto lain yang lebih jelas.")
    else:
        st.success(f"**{plant} — {cond}** ({top1['prob']:.0%})")

    st.subheader("3 kemungkinan teratas")
    for t in res["top"]:
        p_, c_ = inf.pretty(t["label"])
        st.write(f"{p_} — {c_}")
        st.progress(min(max(t["prob"], 0.0), 1.0), text=f"{t['prob']:.1%}")

# ------------------------------------------------------------------ Grad-CAM + info
col_cam, col_info = st.columns([1, 1])
with col_cam:
    st.subheader("Bagian daun yang diperhatikan model")
    if not show_cam:
        st.caption("Grad-CAM dimatikan di sidebar.")
    elif mode != "ENSEMBLE":
        st.caption("Grad-CAM aktif setelah checkpoint model tersedia (mode ENSEMBLE).")
    else:
        overlay = None
        for model, _ in members:  # anggota CNN pertama; ViT dilewati
            try:
                overlay = inf.gradcam_overlay(model, img, classes.index(top1["label"]))
            except Exception as e:
                st.caption(f"Grad-CAM gagal untuk satu anggota: {e}")
            if overlay is not None:
                break
        if overlay is None:
            st.caption("Tidak ada anggota CNN yang mendukung Grad-CAM.")
        else:
            st.image(overlay, caption="Merah = area paling berpengaruh pada tebakan teratas",
                     width="stretch")

with col_info:
    st.subheader("Informasi")
    info = INFO.get(top1["label"])
    if res["status"] == "ok" and info:
        st.markdown(f"**Tanaman:** {info['tanaman']}  \n"
                    f"**Kondisi:** {info['kondisi']}  \n"
                    f"**Jenis penyebab:** {info['agen']}  \n"
                    f"**Penyebab:** *{info['penyebab']}*  \n"
                    f"**Gejala kunci:** {info['gejala']}  \n"
                    f"**Mudah tertukar dengan:** {info['mirip']}")
        st.caption("Informasi ringkas, bukan pengganti diagnosis ahli/penyuluh.")
    else:
        st.caption("Info penyakit ditampilkan bila model cukup yakin.")

with st.expander("Detail model"):
    if cfg:
        st.json({k: v for k, v in cfg.items() if k != "classes"})
    best = inf.RESULTS / "best.json"
    if best.exists():
        st.caption("Model terbaik per skenario (results/best.json)")
        st.dataframe(json.loads(best.read_text()))
