"""Identifikasi penyakit daun: ensemble final S5. Pemilik: Hans (S5).

Jalankan dari root repo:  streamlit run app/streamlit_app.py
(tema warna & font ada di .streamlit/config.toml, hanya terbaca bila dijalankan dari root repo)

Mode:
  ENSEMBLE  results/s5/final_ensemble.json ada DAN semua checkpoint anggota bisa dimuat.
  DEMO      selain itu. Probabilitas palsu (deterministik per foto) hanya untuk menguji tampilan.

Tampilan: gaya lembar herbarium, tiga langkah: 1 foto, 2 hasil, 3 penjelasan (Grad-CAM + catatan penyakit).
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
         --serif:'EB Garamond', Garamond, 'Times New Roman', serif; --sans:'IBM Plex Sans', 'Segoe UI', sans-serif;
         --fit:calc(100vh - 370px); }}
html, body, [data-testid="stAppViewContainer"] {{ font-family:var(--sans); color:var(--ink); }}
[data-testid="stHeader"] {{ background:transparent; height:2.2rem; }}
[data-testid="stAppViewContainer"] {{ background-color:var(--blotter); background-image:url("{VENATION}"); background-size:560px 560px; }}
[data-testid="stSidebar"] {{ background-image:url("{VENATION}"); background-size:560px 560px; }}
[data-testid="stMainBlockContainer"], .block-container {{ max-width:1500px; padding:1.3rem 2rem 1rem; }}
[data-testid="stSidebarUserContent"] {{ padding-top:.4rem; padding-bottom:.6rem; }}
[data-testid="stSidebarHeader"] {{ height:2.4rem; min-height:0; }}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{ gap:.7rem; }}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {{ gap:.6rem; }}
[data-testid="stMarkdownContainer"] {{ margin-bottom:0 !important; }}  /* bawaan Streamlit -1rem membuat blok HTML saling tumpuk */
[data-testid="stMarkdownContainer"] > :last-child {{ margin-bottom:0; }}
:focus-visible {{ outline:2px solid var(--ink) !important; outline-offset:2px; }}

.hb-title {{ font-family:var(--serif); font-weight:500; font-size:clamp(1.9rem, 2.6vw, 2.6rem); line-height:1.02;
             letter-spacing:-0.01em; margin:0 0 .25rem; }}
.hb-lead {{ font-size:.95rem; line-height:1.45; margin:0 0 .35rem; max-width:62em; color:rgba(46,42,36,.85); }}

.step {{ display:flex; align-items:center; gap:.55rem; font-family:var(--serif); font-size:1.22rem; line-height:1.2; margin:0; }}
.step span {{ display:inline-flex; align-items:center; justify-content:center; width:1.55rem; height:1.55rem; flex:none;
              background:var(--chl); color:var(--paper); font-family:var(--sans); font-size:.82rem; font-weight:600; }}

.sheet {{ background:var(--paper); position:relative; padding:1rem 1rem .6rem; margin:0 6px 8px 0;
          box-shadow:0 1px 0 #B9BEAC, 3px 4px 0 -1px var(--paper), 3px 4px 0 0 #A9AE9C, 6px 8px 0 -1px var(--paper), 6px 8px 0 0 #A9AE9C; }}
.mount {{ position:relative; display:flex; justify-content:center; align-items:center; }}
.mount .frame {{ position:relative; display:inline-block; line-height:0; }}
.mount img.spec {{ max-width:100%; max-height:max(230px, var(--fit)); display:block; }}
.mount svg {{ width:100%; height:auto; max-height:max(230px, var(--fit)); }}
.strap {{ position:absolute; height:12px; width:50px; background:rgba(232,228,211,.92); border:1px solid rgba(46,42,36,.12); }}
.caption {{ display:flex; justify-content:space-between; gap:.6rem; font-size:.72rem; color:rgba(46,42,36,.7); margin-top:.6rem; }}
.stamp {{ position:absolute; top:.6rem; right:.7rem; border:2px solid var(--nec); color:var(--nec); padding:.12rem .45rem;
          font-weight:600; font-size:.74rem; line-height:1.2; background:var(--paper); z-index:3; }}

.card {{ background:var(--paper); padding:1rem 1.1rem 1.05rem; border-top:5px solid var(--st, var(--chl)); }}
.verdict {{ display:inline-block; font-size:.78rem; font-weight:600; padding:.2rem .55rem; color:var(--paper); background:var(--st); }}
.verdict.warn {{ color:var(--ink); }}
.plant {{ font-size:.86rem; color:rgba(46,42,36,.75); margin:.75rem 0 .05rem; }}
.disease {{ font-family:var(--serif); font-size:clamp(1.55rem, 2vw, 2rem); line-height:1.08; margin:0 0 .2rem; }}
.cause {{ font-family:var(--serif); font-size:1.02rem; color:rgba(46,42,36,.8); margin:0; }}
.conf {{ display:flex; align-items:baseline; gap:.55rem; margin:.8rem 0 0; }}
.conf b {{ font-family:var(--serif); font-weight:500; font-size:2.5rem; line-height:1; font-variant-numeric:tabular-nums; }}
.conf span {{ font-size:.8rem; color:rgba(46,42,36,.75); }}
.advice {{ font-size:.84rem; line-height:1.45; margin:.7rem 0 0; padding:.55rem .65rem; background:var(--blotter); }}
.sub {{ font-size:.8rem; font-weight:600; margin:1rem 0 .4rem; }}
.slips {{ margin:0; padding:0; list-style:none; display:grid; gap:.5rem; }}
.slips li {{ margin:0; padding:0; }}
.slip-row {{ display:flex; justify-content:space-between; gap:.8rem; font-size:.84rem; line-height:1.3; }}
.slip-row span:last-child {{ font-variant-numeric:tabular-nums; flex:none; }}
.bar {{ height:4px; background:rgba(46,42,36,.1); margin-top:.25rem; }}
.bar > div {{ height:4px; background:var(--chl); }}
.slips li + li .bar > div {{ background:rgba(79,106,44,.45); }}

.panel {{ background:var(--paper); padding:1rem 1.1rem; }}
.panel .sub:first-child {{ margin-top:0; }}
.cam {{ margin:0; }}
.cam img {{ width:100%; max-height:max(160px, calc(100vh - 560px)); object-fit:contain; display:block; margin:0 auto; }}
.scale {{ display:flex; flex-wrap:wrap; justify-content:space-between; gap:.25rem .5rem; font-size:.7rem; margin:.5rem 0 .35rem; }}
.scale i {{ order:-1; flex:0 0 100%; height:6px; background:linear-gradient(90deg, #30409f, #2bb3d9, #7fd34e, #f5d327, #c8261c); }}
.muted {{ font-size:.8rem; color:rgba(46,42,36,.75); line-height:1.45; margin:.2rem 0 0; }}
.notes {{ margin:0; font-size:.83rem; line-height:1.42; }}
.notes dt {{ color:rgba(46,42,36,.65); font-size:.74rem; margin-top:.5rem; }}
.notes dt:first-child {{ margin-top:0; }}
.notes dd {{ margin:.05rem 0 0; }}
.legend {{ margin:0; padding:0; list-style:none; font-size:.86rem; line-height:1.45; display:grid; gap:.8rem; }}
.legend li {{ display:flex; gap:.6rem; align-items:baseline; margin:0; }}
.sw {{ width:.8rem; height:.8rem; flex:none; display:inline-block; transform:translateY(1px); }}

[data-testid="stFileUploaderDropzone"] {{ background:var(--paper); border:1.5px dashed var(--chl); border-radius:0; padding:.55rem .75rem; }}
[data-testid="stFileUploaderDropzoneInstructions"] {{ display:none; }}
[data-testid="stSidebar"] h2 {{ font-family:var(--serif); font-weight:500; padding:0 0 .2rem; font-size:1.35rem; }}
.side-mode {{ border-left:3px solid var(--nec); padding:.15rem 0 .15rem .6rem; font-size:.82rem; line-height:1.4; }}
.side-mode.on {{ border-color:var(--chl); }}
.side-foot {{ font-size:.72rem; line-height:1.45; color:rgba(46,42,36,.8); margin-top:.6rem; }}

/* laptop kecil & tablet: foto + hasil berdampingan, penjelasan turun ke baris sendiri */
@media (max-width: 1250px) and (min-width: 641px) {{
  .st-key-body [data-testid="stHorizontalBlock"] {{ flex-wrap:wrap; }}
  .st-key-body [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{ min-width:calc(50% - 1rem) !important; flex:1 1 calc(50% - 1rem) !important; }}
  .st-key-body [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) {{ flex-basis:100% !important; }}
  .cam img {{ max-height:300px; width:auto; max-width:100%; }}
}}
@media (max-width: 640px) {{
  :root {{ --fit:52vh; }}
  [data-testid="stMainBlockContainer"], .block-container {{ padding:2.6rem 1rem 2rem; }}
  .cam img {{ max-height:320px; }}
}}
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
<g font-family="IBM Plex Sans, Segoe UI, sans-serif" font-size="18" fill="{INK}">
<text x="338" y="36">Satu daun mengisi bingkai.</text>
<text x="338" y="58" fill-opacity=".72">Daun kecil menurunkan akurasi.</text>
<text x="338" y="152">Bercak terlihat tajam.</text>
<text x="338" y="174" fill-opacity=".72">Ini cincin konsentris early</text>
<text x="338" y="196" fill-opacity=".72">blight dengan halo kuning.</text>
<text x="338" y="286">Latar polos bila bisa.</text>
<text x="338" y="308" fill-opacity=".72">Model belajar dari foto lab.</text>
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


def sheet(photo=None, caption=None, stamp=None):
    """Lembar herbarium berisi foto. photo = data URI, atau None (gambar petunjuk cara memotret)."""
    if photo:
        body = (f'<span class="frame"><img class="spec" src="{photo}" alt="Foto daun yang diunggah">'
                '<span class="strap" style="top:-5px;left:14%"></span>'
                '<span class="strap" style="bottom:-5px;right:16%"></span></span>')
    else:
        body = LEAF_SVG
    stamp_html = f'<div class="stamp">{stamp}</div>' if stamp else ""
    cap = f'<div class="caption"><span>{caption[0]}</span><span>{caption[1]}</span></div>' if caption else ""
    return f'<figure class="sheet">{stamp_html}<div class="mount">{body}</div>{cap}</figure>'


def step(n, title):
    return f'<div class="step"><span>{n}</span>{title}</div>'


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
        show(f'<div class="side-mode on"><b>Model siap.</b> Ensemble dari {len(members)} model.</div>')
    else:
        show(f'<div class="side-mode"><b>Mode demo.</b> Tebakan dibuat acak dari isi file, hanya untuk menguji '
             f'tampilan.<br>{html.escape(reason)}</div>')
    default_t = float(cfg.get("threshold", 0.5)) if cfg else 0.5
    threshold = st.slider("Batas yakin", 0.0, 1.0, default_t, 0.01,
                          help="Kalau peluang tebakan teratas di bawah angka ini, app menjawab 'tidak yakin'.")
    cfg_tta = cfg.get("tta", "s1x8") if cfg else "s1x8"
    tta_mode = cfg_tta if cfg_tta in ("flip", "s1x8") else "s1x8"
    tta = st.toggle("Cek foto dari 8 sudut (TTA)", value=cfg_tta not in (False, "none"),
                    help="Prediksi dirata-rata dari 8 versi foto: utuh, dibalik, potongan tengah dan empat sudut. "
                         "Membantu bila daun kecil di foto.")
    show_cam = st.toggle("Tampilkan Grad-CAM", value=True)
    with st.expander("Detail model"):
        if mode == "ENSEMBLE":
            st.markdown("\n".join(f"- {m['family']}, {m['scenario'].upper()}, bobot {m.get('weight', 1):.2f}"
                                  for m in cfg["members"]))
            if cfg.get("pd_dev_macro_f1") is not None:
                st.caption(f"Aturan {cfg.get('rule', cfg['method'])}. Macro-F1: {cfg.get('val_macro_f1', 0):.3f} "
                           f"di val PlantVillage, {cfg['pd_dev_macro_f1']:.3f} di PlantDoc dev.")
        elif cfg:
            st.json({k: v for k, v in cfg.items() if k != "classes"}, expanded=False)
        else:
            st.write("Belum ada final_ensemble.json.")
    show(f'<p class="side-foot">Data latih: PlantVillage, {N_FOTO} foto, 39 kelas termasuk satu kelas tanpa daun. '
         'Uji lapangan: PlantDoc (Singh dkk. 2020). Tugas akhir Data Mining Kelompok 9. '
         'Bukan pengganti diagnosis penyuluh pertanian.</p>')

# ------------------------------------------------------------------ kepala
show('<div class="hb-title" role="heading" aria-level="1">Herbarium penyakit daun</div>'
     '<p class="hb-lead">Unggah foto satu daun, lalu model menebak tanaman dan penyakitnya (14 tanaman, 38 kondisi). '
     'Paling akurat untuk foto dekat dengan latar polos.</p>')

# ------------------------------------------------------------------ badan: 1 foto | 2 hasil | 3 penjelasan
body_box = st.container(key="body")
col_photo, col_result, col_why = body_box.columns([9, 9, 7], gap="medium")
with col_photo:
    show(step(1, "Foto daun"))
    up = st.file_uploader("Foto satu daun (JPG atau PNG)", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

if up is None:
    with col_photo:
        show(sheet())
    with col_result:
        show(step(2, "Hasil"))
        show(f'<div class="card"><ul class="legend">'
             f'<li><span class="sw" style="background:{CHLOROPHYLL}"></span><span><b>Cukup yakin</b><br>'
             f'Nama penyakit, penyebab, dan gejalanya ditampilkan.</span></li>'
             f'<li><span class="sw" style="background:{CHLOROSIS}"></span><span><b>Tidak yakin</b><br>'
             f'Model punya dugaan, tapi peluangnya di bawah batas yakin.</span></li>'
             f'<li><span class="sw" style="background:{NECROSIS}"></span><span><b>Mungkin tidak ada daun</b><br>'
             f'Foto lebih mirip latar kosong daripada daun.</span></li></ul></div>')
    with col_why:
        show(step(3, "Penjelasan"))
        show('<div class="panel"><p class="muted" style="margin:0">Setelah foto diunggah, di sini muncul peta '
             'Grad-CAM (bagian daun yang dilihat model) dan catatan gejala penyakitnya.</p></div>')
    st.stop()

raw = up.getvalue()
img = Image.open(io.BytesIO(raw)).convert("RGB")
with col_photo:
    show(sheet(data_uri(img), (f"No. {hashlib.sha256(raw).hexdigest()[:8]}", tanggal(datetime.date.today())),
               stamp="Mode demo<br>tebakan palsu" if mode != "ENSEMBLE" else None))

with col_result:
    show(step(2, "Hasil"))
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

with col_result:
    cause = binomial(info.get("penyebab", "-"))
    who = (f'<p class="plant">{html.escape(plant)}</p><div class="disease">{html.escape(cond)}</div>'
           + (f'<p class="cause">{cause}</p>' if cause != "-" else ""))
    conf = f'<div class="conf"><b>{pct(top1["prob"])}</b><span>keyakinan model</span></div>'
    if status == "ok":
        color, verdict, body = CHLOROPHYLL, "Cukup yakin", who + conf
    elif status == "uncertain":
        color, verdict = CHLOROSIS, "Tidak yakin"
        body = (f'<p class="plant">Dugaan terkuat: {html.escape(plant)}</p><div class="disease">{html.escape(cond)}</div>'
                + conf + f'<p class="advice">Di bawah batas yakin {pct(threshold)}. Coba foto lebih dekat dan tajam, '
                         'dengan satu daun memenuhi bingkai.</p>')
    else:
        color, verdict = NECROSIS, "Mungkin tidak ada daun"
        body = (f'<div class="disease" style="margin-top:.75rem">Daun tidak terdeteksi</div>'
                f'<p class="advice">Peluang foto ini hanya latar: <b>{pct(res["p_background"])}</b>. Kalau memang ada daun, '
                'dekatkan kamera sampai satu daun memenuhi bingkai.</p>')
    slips = "".join(
        f'<li><div class="slip-row"><span>{html.escape(slip_name(t["label"]))}</span>'
        f'<span>{pct(t["prob"])}</span></div><div class="bar"><div style="width:{min(max(t["prob"], 0), 1) * 100:.1f}%">'
        f'</div></div></li>' for t in res["top"])
    top3 = "" if status == "maybe_no_leaf" else f'<div class="sub">3 kemungkinan teratas</div><ul class="slips">{slips}</ul>'
    warn = " warn" if status == "uncertain" else ""
    show(f'<div class="card" style="--st:{color}"><span class="verdict{warn}">{verdict}</span>{body}{top3}</div>')

with col_why:
    show(step(3, "Penjelasan"))
    side = ['<div class="panel"><div class="sub">Bagian yang dilihat model</div>']
    if status == "maybe_no_leaf":
        side.append('<p class="muted">Tidak ditampilkan karena tidak ada daun yang terdeteksi.</p>')
    elif not show_cam:
        side.append('<p class="muted">Grad-CAM dimatikan di pengaturan.</p>')
    elif mode != "ENSEMBLE":
        side.append('<p class="muted">Peta Grad-CAM muncul setelah model tersedia. Mode demo tidak punya '
                    'model yang bisa ditanya.</p>')
    else:
        overlay, errs = None, []
        with st.spinner("Menghitung Grad-CAM ..."):
            for model, _ in members:  # anggota CNN pertama; ViT dilewati
                try:
                    overlay = inf.gradcam_overlay(model, img, classes.index(top1["label"]))
                except Exception as e:
                    errs.append(html.escape(str(e)))
                if overlay is not None:
                    break
        if overlay is None:
            side.append('<p class="muted">Tidak ada anggota CNN yang mendukung Grad-CAM.'
                        + (f' Galat: {errs[0]}' if errs else '') + '</p>')
        else:
            side.append(f'<figure class="cam"><img src="{data_uri(Image.fromarray(overlay), 480)}" '
                        'alt="Peta Grad-CAM untuk tebakan teratas"></figure>'
                        '<div class="scale">kurang berpengaruh<i></i>paling berpengaruh</div>')
    if status == "ok" and info:
        side.append(f'<div class="sub">Catatan penyakit</div><dl class="notes"><dt>Penyebab</dt><dd>{html.escape(info["agen"])}</dd>'
                    f'<dt>Gejala kunci</dt><dd>{html.escape(info["gejala"])}</dd>'
                    f'<dt>Mirip dengan</dt><dd>{html.escape(info["mirip"])}</dd></dl>')
    elif status == "uncertain":
        side.append('<p class="muted" style="margin-top:.7rem">Catatan gejala baru ditampilkan kalau model cukup yakin.</p>')
    side.append("</div>")
    show("".join(side))
