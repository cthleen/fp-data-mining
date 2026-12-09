"""Identifikasi penyakit daun: ensemble final S5. Pemilik: Hans (S5).

Jalankan dari root repo:  streamlit run app/streamlit_app.py
(tema warna & font ada di .streamlit/config.toml, hanya terbaca bila dijalankan dari root repo)

Mode:
  ENSEMBLE  results/s5/final_ensemble.json ada DAN semua checkpoint anggota bisa dimuat.
  DEMO      selain itu. Probabilitas palsu (deterministik per foto) hanya untuk menguji tampilan.

Tampilan: lembar herbarium. Foto ditempel sebagai spesimen, hasil model ditulis di label determinasi
(pojok kanan bawah, seperti label herbarium sungguhan). Tebakan yang belum cukup yakin ditulis "indet."
"""
import base64
import datetime
import hashlib
import html
import io
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

import inference as inf
from disease_info import INFO

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="Herbarium penyakit daun", page_icon="🌿", layout="wide")

# Angka dari laporan tim, bukan karangan. Ganti bila hasil berubah.
N_FOTO = "55.448"           # PlantVillage (Mendeley), 39 kelas
S1_PLANTDOC_ACC = "41,1%"   # results/s1/README.md: resep akhir, PlantDoc dev, TTA 8 + 28 kelas, rata-rata 3 seed

INK, PAPER, BLOTTER = "#2E2A24", "#F3F4EE", "#D6DACB"
CHLOROPHYLL, CHLOROSIS, NECROSIS = "#4F6A2C", "#C7A52A", "#6E4226"
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober",
         "November", "Desember"]

def venation_tile(size=560, n=9, seed=9):
    """Pola latar: jaringan urat daun (areole, petak terkecil yang dibatasi urat) seperti daun yang diterawang.
    Voronoi dari titik grid yang digeser acak, disalin 3x3 supaya ubin menyambung tanpa jahitan.
    Ketebalan urat bervariasi, sebagian petak diberi urat kecil yang berujung bebas. -> data URI SVG."""
    from scipy.spatial import Voronoi
    rng = np.random.default_rng(seed)
    step = size / n
    g = (np.stack(np.meshgrid(np.arange(n), np.arange(n)), -1).reshape(-1, 2) + 0.5) * step
    pts = g + rng.uniform(-0.38, 0.38, g.shape) * step
    offs = np.array([(dx, dy) for dx in (-size, 0, size) for dy in (-size, 0, size)])
    allp = np.concatenate([pts + o for o in offs])
    vor = Voronoi(allp)
    inner = lambda i: 0 <= allp[i][0] < size and 0 <= allp[i][1] < size
    paths = {0.6: [], 1.0: [], 1.7: []}
    for (a, b), (va, vb) in zip(vor.ridge_points, vor.ridge_vertices):
        if -1 in (va, vb) or not (inner(a) or inner(b)):
            continue
        (x1, y1), (x2, y2) = vor.vertices[va], vor.vertices[vb]
        # ketebalan ditentukan dari posisi tengah ruas (bukan urutan), supaya salinan di tepi ubin sama tebalnya
        mx, my = ((x1 + x2) / 2) % size, ((y1 + y2) / 2) % size
        h = (np.sin(mx * 12.9898 + my * 78.233) * 43758.5453) % 1
        w = 1.7 if h < .12 else (1.0 if h < .45 else 0.6)
        paths[w].append(f"M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}")
    for i, (x, y) in enumerate(pts):  # urat kecil berujung bebas, mulai dari tepi petak ke arah tengah
        if rng.random() < .55:
            reg = vor.regions[vor.point_region[len(pts) * 4 + i]]  # offs[4] = (0, 0)
            vs = [vor.vertices[v] for v in reg if v != -1]
            if len(vs) >= 3:
                ex, ey = vs[rng.integers(len(vs))]
                tx, ty = x + (ex - x) * .1, y + (ey - y) * .1
                bx, by = x + rng.uniform(-.25, .25) * step, y + rng.uniform(-.25, .25) * step
                paths[0.6].append(f"M{ex:.1f} {ey:.1f}Q{bx:.1f} {by:.1f} {tx:.1f} {ty:.1f}")
    body = "".join(f'<path d="{"".join(d)}" stroke-width="{w}"/>' for w, d in paths.items() if d)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
           f'<g fill="none" stroke="{INK}" stroke-opacity=".085" stroke-linecap="round">{body}</g></svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


VENATION = venation_tile()

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,400;0,500;1,400&family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400&display=swap');
:root {{ --ink:{INK}; --paper:{PAPER}; --blotter:{BLOTTER}; --chl:{CHLOROPHYLL}; --cls:{CHLOROSIS}; --nec:{NECROSIS};
         --serif:'EB Garamond', Garamond, 'Times New Roman', serif; --sans:'IBM Plex Sans', 'Segoe UI', sans-serif; }}
html, body, [data-testid="stAppViewContainer"] {{ font-family:var(--sans); color:var(--ink); }}
[data-testid="stHeader"] {{ background:transparent; }}
[data-testid="stAppViewContainer"] {{ background-color:var(--blotter); background-image:url("{VENATION}"); background-size:560px 560px; }}
[data-testid="stSidebar"] {{ background-image:url("{VENATION}"); background-size:560px 560px; }}
[data-testid="stMainBlockContainer"], .block-container {{ max-width:1240px; padding-top:2.2rem; padding-bottom:3rem; }}
:focus-visible {{ outline:2px solid var(--ink) !important; outline-offset:2px; }}

.hb-title {{ font-family:var(--serif); font-weight:400; font-size:clamp(2.4rem, 4.6vw, 3.9rem); line-height:1.02;
             letter-spacing:-0.01em; margin:0 0 .6rem 0; padding:0; }}
.hb-lead {{ font-size:1.06rem; line-height:1.55; max-width:36em; margin:0; }}
.hb-caveat {{ font-size:.9rem; line-height:1.5; background:var(--paper); padding:.75rem .9rem; margin:.5rem 0 0; max-width:26em; }}
.hb-caveat b {{ font-weight:600; }}
.hb-ph {{ background:repeating-linear-gradient(135deg, transparent 0 6px, rgba(46,42,36,.08) 6px 7px); padding:0 .25em; }}

.sheet {{ background:var(--paper); position:relative; padding:3.4rem 2.2rem 1.6rem; margin:0 0 2.2rem;
          box-shadow:0 1px 0 #B9BEAC, 3px 4px 0 -1px var(--paper), 3px 4px 0 0 #A9AE9C, 6px 8px 0 -1px var(--paper), 6px 8px 0 0 #A9AE9C; }}
.mount {{ position:relative; display:flex; justify-content:center; align-items:center; min-height:300px; }}
.mount img.spec {{ max-width:100%; max-height:560px; display:block; }}
.strap {{ position:absolute; height:14px; width:58px; background:rgba(232,228,211,.92); border:1px solid rgba(46,42,36,.12); }}
.mount svg {{ width:100%; height:auto; max-width:620px; }}
.label {{ width:min(100%, 25rem); margin:1.6rem 0 0 auto; border:1px solid var(--ink); padding:.7rem .9rem .8rem;
          font-size:.9rem; background:var(--paper); position:relative; }}
.label h4 {{ font-family:var(--serif); font-weight:500; font-size:1.12rem; margin:0 0 .45rem; padding:0; letter-spacing:0; }}
.label dl {{ display:grid; grid-template-columns:6.4rem 1fr; gap:.18rem .6rem; margin:0; }}
.label dt {{ color:rgba(46,42,36,.72); }}
.label dd {{ margin:0; min-height:1.25em; border-bottom:1px dotted rgba(46,42,36,.45); }}
.label dd i {{ font-family:var(--serif); font-size:1.08rem; }}
.stamp {{ position:absolute; top:1.1rem; right:1.2rem; border:2px solid var(--nec); color:var(--nec); padding:.2rem .55rem;
          font-weight:600; font-size:.82rem; line-height:1.25; background:var(--paper); z-index:3; }}

.det-status {{ display:flex; gap:.55rem; align-items:baseline; font-size:.95rem; margin:.2rem 0 .3rem; }}
.sw {{ width:.8rem; height:.8rem; flex:none; display:inline-block; transform:translateY(1px); }}
.det-name {{ font-family:var(--serif); font-size:2.15rem; line-height:1.08; margin:.1rem 0 .25rem; }}
.det-name.indet {{ font-style:italic; }}
.det-guess {{ font-size:.98rem; margin:0 0 1.1rem; }}
.det-cause {{ font-family:var(--serif); font-style:italic; font-size:1.15rem; margin:0 0 1.1rem; }}
.slips {{ margin:0 0 1.4rem; padding:0; list-style:none; }}
.slips li.slip {{ background:var(--paper); padding:.5rem .7rem .55rem; margin:0 0 .35rem 0; }}
.slip-row {{ display:flex; justify-content:space-between; gap:1rem; font-size:.93rem; }}
.slip-row span:last-child {{ font-variant-numeric:tabular-nums; }}
.bar {{ height:3px; background:rgba(46,42,36,.12); margin-top:.35rem; }}
.bar > div {{ height:3px; background:var(--chl); }}
.sec {{ font-family:var(--serif); font-size:1.3rem; margin:1.6rem 0 .35rem; }}
.notes {{ display:grid; grid-template-columns:7.5rem 1fr; gap:.3rem .8rem; font-size:.95rem; line-height:1.45; margin:0; }}
.notes dt {{ color:rgba(46,42,36,.72); }} .notes dd {{ margin:0; }}
.muted {{ font-size:.9rem; color:rgba(46,42,36,.75); line-height:1.5; }}
.cam img {{ width:100%; display:block; }}
.foot {{ margin-top:3rem; font-size:.85rem; line-height:1.55; color:rgba(46,42,36,.8); max-width:48em; }}

[data-testid="stFileUploaderDropzone"] {{ background:var(--paper); border:1px dashed var(--ink); border-radius:0; }}
[data-testid="stSidebar"] h2 {{ font-family:var(--serif); font-weight:500; }}
.side-mode {{ border-left:3px solid var(--nec); padding:.1rem 0 .1rem .6rem; font-size:.88rem; line-height:1.45; margin-bottom:1rem; }}
.side-mode.on {{ border-color:var(--chl); }}
.notes + .muted {{ margin-top:.7rem; }}
@media (max-width: 640px) {{ .st-key-body [data-testid="stHorizontalBlock"] {{ flex-direction:column-reverse; }} .sheet {{ padding:1.2rem 1rem 1rem; }} .label {{ width:100%; }} .det-name {{ font-size:1.8rem; }} }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition:none !important; animation:none !important; }} }}
</style>
"""

# Gambar garis daun dengan bercak early blight (cincin konsentris + halo kuning): gejala sungguhan,
# dipakai sebagai petunjuk cara memotret selama belum ada foto.
LEAF_SVG = f"""
<svg viewBox="0 0 640 360" role="img" aria-label="Gambar daun dengan petunjuk cara memotret" xmlns="http://www.w3.org/2000/svg">
<g fill="none" stroke="{INK}" stroke-width="1.3" stroke-linecap="round">
<path d="M190 22 C292 70 322 200 190 300 C58 200 88 70 190 22 Z" fill="#E3E8D3"/>
<path d="M190 22 L190 346"/>
<path d="M190 92 Q160 86 140 66 M190 132 Q150 126 118 104 M190 172 Q146 168 108 146 M190 212 Q152 210 116 190 M190 252 Q160 252 136 236"/>
<path d="M190 92 Q220 86 240 66 M190 132 Q230 126 262 104 M190 172 Q234 168 272 146 M190 212 Q228 210 264 190 M190 252 Q220 252 244 236"/>
</g>
<circle cx="236" cy="156" r="25" fill="{CHLOROSIS}" fill-opacity=".55"/>
<circle cx="236" cy="156" r="14" fill="{NECROSIS}"/>
<circle cx="236" cy="156" r="9.5" fill="none" stroke="{PAPER}" stroke-opacity=".55"/>
<circle cx="236" cy="156" r="5" fill="none" stroke="{PAPER}" stroke-opacity=".55"/>
<circle cx="150" cy="214" r="13" fill="{CHLOROSIS}" fill-opacity=".55"/>
<circle cx="150" cy="214" r="7" fill="{NECROSIS}"/>
<g stroke="{INK}" stroke-width=".8" fill="none">
<path d="M200 28 L330 40"/><path d="M262 156 L330 156"/><path d="M60 330 L120 330 L330 290"/>
</g>
<g font-family="IBM Plex Sans, Segoe UI, sans-serif" font-size="16" fill="{INK}">
<text x="338" y="36">Satu daun mengisi bingkai.</text>
<text x="338" y="56" fill-opacity=".72">Daun kecil menurunkan akurasi.</text>
<text x="338" y="152">Bercak terlihat tajam.</text>
<text x="338" y="172" fill-opacity=".72">Ini cincin konsentris early</text>
<text x="338" y="192" fill-opacity=".72">blight dengan halo kuning.</text>
<text x="338" y="286">Latar polos bila bisa.</text>
<text x="338" y="306" fill-opacity=".72">Model belajar dari foto lab.</text>
</g>
</svg>
"""


def show(markup):
    """st.markdown tanpa indentasi (indentasi 4 spasi akan dibaca markdown sebagai blok kode)."""
    st.markdown("".join(line.strip() for line in markup.strip().splitlines()), unsafe_allow_html=True)


def data_uri(img, max_side=1000):
    img = img.copy()
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def pct(p):
    return f"{p * 100:.1f}".replace(".", ",") + "%"


def tanggal(d):
    return f"{d.day} {BULAN[d.month - 1]} {d.year}"


def binomial(text):
    """'Alternaria linariae (= A. tomatophila)' -> nama ilmiah miring, keterangan dalam kurung tegak."""
    if text in ("", "-"):
        return "-"
    name, sep, rest = text.partition(" (")
    return f"<i>{html.escape(name)}</i>" + (html.escape(f" ({rest}") if sep else "")


def slip_name(label):
    i = INFO.get(label)
    return f"{i['tanaman']}, {i['kondisi'][0].lower() + i['kondisi'][1:]}" if i else " ".join(inf.pretty(label))


def sheet(photo=None, fields=None, stamp=None):
    """Lembar herbarium. photo = data URI atau None (gambar petunjuk). fields = isi label atau None (label kosong)."""
    rows = fields or {k: "" for k in ("Tanaman", "Determinasi", "Penyebab", "Keyakinan", "Det.", "No.", "Tanggal")}
    label = "".join(f"<dt>{html.escape(k)}</dt><dd>{v}</dd>" for k, v in rows.items())
    if photo:
        body = (f'<img class="spec" src="{photo}" alt="Foto daun yang diunggah">'
                '<span class="strap" style="top:-6px;left:18%"></span>'
                '<span class="strap" style="bottom:-6px;right:22%"></span>')
    else:
        body = LEAF_SVG
    stamp_html = f'<div class="stamp">{stamp}</div>' if stamp else ""
    return (f'<figure class="sheet">{stamp_html}<div class="mount">{body}</div>'
            f'<div class="label"><h4>Herbarium digital Kelompok 9</h4><dl>{label}</dl></div></figure>')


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
    reason = "results/s5/final_ensemble.json belum ada. Notebook S5 belum dijalankan dengan hasil asli S1–S4."
elif cfg.get("dummy"):
    reason = "final_ensemble.json berasal dari data dummy."
else:
    try:
        members = load_members(json.dumps(cfg, sort_keys=True))
        mode = "ENSEMBLE"
    except Exception as e:  # checkpoint belum diunggah, timm belum terpasang, dll.
        reason = f"Model belum bisa dimuat: {e}"

show(CSS)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Pengaturan")
    if mode == "ENSEMBLE":
        anggota = "".join(f"<br>{html.escape(m['family'])} ({m['scenario']}), bobot {m.get('weight', 1):.3f}"
                          for m in cfg["members"])
        show(f'<div class="side-mode on"><b>Ensemble aktif</b>, aturan {html.escape(cfg.get("rule", cfg["method"]))}, '
             f'{len(members)} model.{anggota}</div>')
    else:
        show(f'<div class="side-mode"><b>Mode demo.</b> Tebakan dibuat acak dari isi file, hanya untuk menguji '
             f'tampilan.<br>{html.escape(reason)}</div>')
    default_t = float(cfg.get("threshold", 0.5)) if cfg else 0.5
    threshold = st.slider("Ambang yakin", 0.0, 1.0, default_t, 0.01,
                          help="Bila peluang tebakan teratas di bawah ambang ini, label ditulis 'indet.' "
                               "(belum dapat ditentukan). Nilai awal dipilih notebook S5 dari data validasi.")
    cfg_tta = cfg.get("tta", "s1x8") if cfg else "s1x8"
    tta_mode = cfg_tta if cfg_tta in ("flip", "s1x8") else "s1x8"
    tta = st.toggle("TTA 8 tampilan (resep S1)", value=cfg_tta not in (False, "none"),
                    help="Rata-rata prediksi dari 8 versi foto: utuh, flip, potongan tengah dan empat sudut. "
                         "Membantu bila daun kecil di bingkai (foto lapangan). Pada foto close-up efeknya netral "
                         "atau sedikit merugikan. Sekitar 8 kali lebih lambat.")
    show_cam = st.toggle("Tampilkan Grad-CAM", value=True)

# ------------------------------------------------------------------ kepala halaman (70/30)
head_l, head_r = st.columns([7, 3], gap="large")
with head_l:
    show('<h1 class="hb-title">Herbarium penyakit daun</h1>'
         '<p class="hb-lead">Unggah foto satu daun. Model menebak satu dari 38 kombinasi tanaman dan kondisi '
         'pada 14 tanaman, lalu menulis tebakannya di label spesimen.</p>')
with head_r:
    if mode == "ENSEMBLE" and cfg.get("pd_dev_macro_f1") is not None:
        field = (f"Ensemble ini mencapai macro-F1 <b>{cfg['pd_dev_macro_f1']:.3f}</b> di PlantDoc dev "
                 f"dan <b>{cfg.get('val_macro_f1', float('nan')):.3f}</b> di val PlantVillage.")
    else:
        field = ('Angka ensemble: <span class="hb-ph">[menyusul setelah hasil S1–S4]</span>. '
                 f'Sebagai pembanding, B0 resep akhir S1 benar <b>{S1_PLANTDOC_ACC}</b> di foto lapangan PlantDoc.')
    show(f'<p class="hb-caveat">Model belajar dari {N_FOTO} foto lab berlatar polos. Di foto lapangan ia jauh '
         f'lebih sering salah. {field} Cocokkan gejalanya sendiri.</p>')

# ------------------------------------------------------------------ badan (60/40)
FOOT = ('<p class="foot">Data latih: PlantVillage (Mendeley), 55.448 foto, 39 kelas termasuk satu kelas latar tanpa daun. '
        'Uji lapangan: PlantDoc (Singh dkk. 2020). Tugas akhir Data Mining Kelompok 9. '
        'Bukan pengganti diagnosis penyuluh pertanian.</p>')
body_box = st.container(key="body")  # di layar sempit kolom kanan (unggah & hasil) naik ke atas lewat CSS
col_sheet, col_det = body_box.columns([3, 2], gap="large")
with col_det:
    up = st.file_uploader("Foto satu daun (JPG atau PNG)", type=["jpg", "jpeg", "png"])

if up is None:
    with col_sheet:
        show(sheet())
    with col_det:
        show('<p class="muted">Belum ada spesimen. Label spesimen terisi setelah foto diunggah. '
             'Foto yang mengikuti petunjuk di gambar daun memberi tebakan yang paling bisa dipercaya.</p>')
    show(FOOT)
    st.stop()

raw = up.getvalue()
img = Image.open(io.BytesIO(raw)).convert("RGB")

with st.spinner("Memeriksa daun ..."):
    if mode == "ENSEMBLE":
        prob = inf.predict_image(members, img, method=cfg["method"],
                                 temperature=float(cfg.get("temperature", 1.0)), tta=tta_mode if tta else "none")
    else:
        prob = inf.demo_probs(raw, len(classes))
res = inf.decide(prob, classes, threshold=threshold)
top1 = res["top"][0]
info = INFO.get(top1["label"], {})
plant = info.get("tanaman") or inf.pretty(top1["label"])[0]
cond = info.get("kondisi") or inf.pretty(top1["label"])[1]
status = res["status"]

det_by = (f"ensemble {html.escape(cfg.get('rule', cfg['method']))}, {len(members)} model" if mode == "ENSEMBLE"
          else "mode demo (tebakan palsu)")
fields = {
    "Tanaman": html.escape(plant),
    "Determinasi": html.escape(cond) if status == "ok" else f"indet. (dugaan: {html.escape(cond)})",
    "Penyebab": binomial(info.get("penyebab", "-")) if status == "ok" else "-",
    "Keyakinan": pct(top1["prob"]),
    "Det.": det_by,
    "No.": hashlib.sha256(raw).hexdigest()[:8],
    "Tanggal": tanggal(datetime.date.today()),
}
with col_sheet:
    show(sheet(data_uri(img), fields, stamp="Mode demo<br>tebakan palsu" if mode != "ENSEMBLE" else None))

with col_det:
    if status == "ok":
        sw, line = CHLOROPHYLL, f"Cukup yakin, di atas ambang {pct(threshold)}."
    elif status == "uncertain":
        sw, line = CHLOROSIS, (f"Tidak yakin. Peluang tertinggi {pct(top1['prob'])}, di bawah ambang {pct(threshold)}. "
                               "Coba foto lebih dekat dan lebih tajam.")
    else:
        sw, line = NECROSIS, (f"Mungkin tidak ada daun: kelas latar {pct(res['p_background'])}. Ini juga sering terjadi "
                              "pada foto lapangan berlatar ramai. Kalau memang ada daun, dekatkan kamera sampai satu "
                              "daun memenuhi bingkai.")
    cause = binomial(info.get("penyebab", "-"))
    name = f"{html.escape(plant)}, {html.escape(cond[0].lower() + cond[1:])}"
    if status == "ok":
        body = f'<div class="det-name">{name}</div>' + (f'<p class="det-cause">{cause}</p>' if cause != "-" else "")
    else:  # belum dapat ditentukan: tebakan turun derajat jadi dugaan
        body = f'<div class="det-name indet">indet.</div><p class="det-guess">Dugaan terkuat: {name}</p>'
    show(f'<div class="det-status"><span class="sw" style="background:{sw}"></span><span>{line}</span></div>{body}')

    slips = "".join(
        f'<li class="slip"><div class="slip-row"><span>{html.escape(slip_name(t["label"]))}</span>'
        f'<span>{pct(t["prob"])}</span></div><div class="bar"><div style="width:{min(max(t["prob"], 0), 1) * 100:.1f}%">'
        f'</div></div></li>' for t in res["top"])
    show(f'<div class="sec">Tiga kelas daun teratas</div><ul class="slips">{slips}</ul>')

    show('<div class="sec">Bagian yang dilihat model</div>')
    if not show_cam:
        show('<p class="muted">Grad-CAM dimatikan di pengaturan.</p>')
    elif mode != "ENSEMBLE":
        show('<p class="muted">Peta Grad-CAM muncul setelah checkpoint model tersedia. Mode demo tidak punya model '
             'yang bisa ditanya.</p>')
    else:
        overlay = None
        for model, _ in members:  # anggota CNN pertama; ViT dilewati
            try:
                overlay = inf.gradcam_overlay(model, img, classes.index(top1["label"]))
            except Exception as e:
                show(f'<p class="muted">Grad-CAM gagal untuk satu anggota: {html.escape(str(e))}</p>')
            if overlay is not None:
                break
        if overlay is None:
            show('<p class="muted">Tidak ada anggota CNN yang mendukung Grad-CAM.</p>')
        else:
            show(f'<figure class="cam"><img src="{data_uri(Image.fromarray(overlay))}" '
                 'alt="Peta Grad-CAM untuk tebakan teratas"></figure>'
                 '<p class="muted">Merah: area yang paling menentukan tebakan teratas. Kalau merahnya di latar, '
                 'tebakan itu tidak berasal dari daun.</p>')

    show('<div class="sec">Catatan</div>')
    if status == "ok" and info:
        show(f'<dl class="notes"><dt>Jenis penyebab</dt><dd>{html.escape(info["agen"])}</dd>'
             f'<dt>Gejala kunci</dt><dd>{html.escape(info["gejala"])}</dd>'
             f'<dt>Mudah tertukar</dt><dd>{html.escape(info["mirip"])}</dd></dl>'
             '<p class="muted">Ringkasan dari catatan tim, bukan pengganti diagnosis penyuluh.</p>')
    else:
        show('<p class="muted">Catatan gejala hanya ditulis bila determinasi cukup yakin. '
             'Untuk dugaan, lihat daftar kemungkinan di atas.</p>')

with st.expander("Detail model"):
    if cfg:
        st.json({k: v for k, v in cfg.items() if k != "classes"})
    else:
        st.write("Belum ada final_ensemble.json.")
    best = inf.RESULTS / "best.json"
    if best.exists():
        st.caption("Model terbaik per skenario (results/best.json)")
        st.dataframe(json.loads(best.read_text()))

show(FOOT)
