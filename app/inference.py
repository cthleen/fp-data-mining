"""Inferensi ensemble untuk S5 dan Streamlit. Pemilik: Hans (S5).

Dipakai dua tempat supaya aturannya sama persis:
  - notebooks/s5_ensemble_deploy.ipynb  (combine, fit_temperature, decide)
  - app/streamlit_app.py                (load_ensemble, predict_image, gradcam_overlay, decide)

Kontrak probabilitas (lihat src/train.py): array (N, 39), baris mengikuti splits/*.csv,
kolom mengikuti data.classes() (urut abjad).
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BACKGROUND = "Background_without_leaves"
RESULTS = Path(os.getenv("FPDM_RESULTS", ROOT / "results"))  # sama dengan src/runlog.py
FINAL_CONFIG = RESULTS / "s5" / "final_ensemble.json"
EPS = 1e-7


# ---------------------------------------------------------------- aturan penggabungan
def _normalize(p):
    p = np.clip(p, 0, None)
    return p / p.sum(axis=-1, keepdims=True).clip(EPS)


def combine(probs, method="soft", weights=None):
    """Gabungkan daftar probabilitas anggota [(N, C), ...] -> (N, C).

    hard      : voting mayoritas (proporsi suara; seri dipecah oleh rata-rata probabilitas)
    soft      : rata-rata probabilitas
    weighted  : rata-rata berbobot (weights dinormalkan)
    geometric : rata-rata geometrik (log-linear pooling), lalu dinormalkan
    """
    P = np.stack([np.asarray(p, dtype=np.float64) for p in probs])  # (M, N, C)
    M, N, C = P.shape
    if method == "soft":
        return P.mean(0)
    if method == "weighted":
        w = np.ones(M) if weights is None else np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        return np.tensordot(w, P, axes=1)
    if method == "geometric":
        return _normalize(np.exp(np.log(P + EPS).mean(0)))
    if method == "hard":
        votes = np.zeros((N, C))
        for p in P:
            votes[np.arange(N), p.argmax(1)] += 1
        return _normalize(votes + 1e-3 * P.mean(0))  # tie-break kecil, tidak mengubah mayoritas
    raise ValueError(f"metode tidak dikenal: {method}")


# ---------------------------------------------------------------- kalibrasi & keputusan
def apply_temperature(p, T):
    """Skalakan ulang probabilitas dengan suhu T (T > 1 = lebih rendah hati)."""
    z = np.log(np.asarray(p, dtype=np.float64) + EPS) / T
    z -= z.max(axis=-1, keepdims=True)
    return _normalize(np.exp(z))


def fit_temperature(p_val, y_val):
    """Cari T yang meminimalkan NLL di validasi. Test tidak disentuh."""
    from scipy.optimize import minimize_scalar
    y_val = np.asarray(y_val)

    def nll(T):
        q = apply_temperature(p_val, T)
        return -np.log(q[np.arange(len(y_val)), y_val] + EPS).mean()

    return float(minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded").x)


def leaf_mask(classes):
    """True untuk kelas daun (semua kecuali kelas latar)."""
    return np.array([c != BACKGROUND for c in classes])


def decide_batch(P, classes, threshold=0.5):
    """Versi vektor dari decide() untuk notebook. P (N, C) -> dict array panjang N.

    Tebakan diambil dari kelas DAUN saja (saran S1: di foto lapangan kelas latar sering menang).
    Probabilitas tidak dinormalkan ulang, jadi confidence tetap jujur bila model ragu itu daun.
      pred          indeks kelas daun teratas
      conf          probabilitas kelas itu
      p_background  probabilitas kelas latar
      status        'maybe_no_leaf' (argmax keseluruhan = latar) | 'uncertain' (conf < threshold) | 'ok'
    """
    P = np.atleast_2d(np.asarray(P, dtype=np.float64))
    leaf = leaf_mask(classes)
    pred = np.where(leaf, P, -1.0).argmax(1)
    conf = P[np.arange(len(P)), pred]
    p_bg = P[:, ~leaf].sum(1)
    status = np.where(~leaf[P.argmax(1)], "maybe_no_leaf", np.where(conf < threshold, "uncertain", "ok"))
    return {"pred": pred, "conf": conf, "p_background": p_bg, "status": status}


def decide(prob, classes, threshold=0.5, k=3):
    """Satu vektor probabilitas -> keputusan untuk app.

    top     : k kelas DAUN teratas (kelas latar tidak pernah jadi jawaban)
    status  : 'ok' | 'uncertain' (top-1 daun < threshold) |
              'maybe_no_leaf' (kelas latar paling tinggi: tetap tampilkan tebakan daun, beri peringatan)
    """
    prob = np.asarray(prob, dtype=np.float64)
    d = decide_batch(prob[None], classes, threshold)
    leaf = leaf_mask(classes)
    order = [i for i in np.argsort(prob)[::-1] if leaf[i]][:k]
    top = [{"label": classes[i], "prob": float(prob[i])} for i in order]
    return {"status": str(d["status"][0]), "top": top, "p_background": float(d["p_background"][0])}


def pretty(label):
    """'Tomato___Early_blight' -> ('Tomato', 'Early blight')."""
    plant, _, cond = label.partition("___")
    return plant.replace("_", " ").replace(",", ""), cond.replace("_", " ") or "-"


# ---------------------------------------------------------------- konfigurasi & model
def load_config(path=FINAL_CONFIG):
    """Baca results/s5/final_ensemble.json (ditulis notebook S5). None bila belum ada."""
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def _resolve_checkpoint(member):
    """Urutan: path lokal (relatif ke root repo) -> checkpoint_url. None bila tidak ada."""
    ck = member.get("checkpoint")
    if ck and (ROOT / ck).is_file():
        return ROOT / ck
    if ck and Path(ck).is_file():
        return Path(ck)
    return member.get("checkpoint_url") or None


def load_ensemble(cfg, device="cpu"):
    """-> list[(model, weight)]. Raise bila ada anggota tanpa checkpoint (app lalu masuk mode demo)."""
    import timm
    import torch

    out = []
    for m in cfg["members"]:
        src = _resolve_checkpoint(m)
        if src is None:
            raise FileNotFoundError(f"checkpoint {m.get('run')} belum tersedia")
        model = timm.create_model(m["model"], pretrained=False, num_classes=len(cfg["classes"]))
        if isinstance(src, Path):
            state = torch.load(src, map_location=device)
        else:
            state = torch.hub.load_state_dict_from_url(src, map_location=device, progress=False)
        state = state.get("state_dict", state) if isinstance(state, dict) else state
        model.load_state_dict(state)
        out.append((model.eval().to(device), float(m.get("weight", 1.0))))
    return out


TTA_MODES = ("none", "flip", "s1x8")


def _views(img, tta):
    """Tampilan untuk TTA.
    'none' = 1 tampilan; 'flip' = asli + flip horizontal + flip vertikal;
    's1x8' = 8 tampilan resep S1 (utuh, flip, potongan tengah persegi, tengah 60%, 4 sudut 60%),
             sama dengan yang dipakai S1 untuk mengukur PlantDoc. True dianggap 's1x8'."""
    from PIL import ImageOps
    if tta is True:
        tta = "s1x8"
    if tta == "flip":
        return [img, ImageOps.mirror(img), ImageOps.flip(img)]
    if tta == "s1x8":
        w, h = img.size
        s, cw, ch = min(w, h), int(w * 0.6), int(h * 0.6)
        v = [img, ImageOps.mirror(img), img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)),
             img.crop((int(w * .2), int(h * .2), int(w * .2) + cw, int(h * .2) + ch))]
        return v + [img.crop((x, y, x + cw, y + ch)) for x in (0, w - cw) for y in (0, h - ch)]
    return [img]


def predict_image(members, img, method="soft", temperature=1.0, tta="none", device="cpu"):
    """members dari load_ensemble; img = PIL.Image -> vektor probabilitas (C,).
    TTA: probabilitas tiap anggota dirata-rata atas tampilan dulu, baru digabung antar anggota."""
    import torch
    from src import data

    tf = data.eval_transform()
    x = torch.stack([tf(v.convert("RGB")) for v in _views(img, tta)]).to(device)
    per_member = []
    with torch.inference_mode():
        for model, _ in members:
            per_member.append(model(x).float().softmax(1).mean(0, keepdim=True).cpu().numpy())
    weights = [w for _, w in members]
    p = combine(per_member, method=method, weights=weights)[0]
    return apply_temperature(p[None], temperature)[0] if temperature != 1.0 else p


def demo_probs(img_bytes, n_classes, seed_text="demo"):
    """MODE DEMO: probabilitas palsu tapi deterministik dari isi file (foto sama -> hasil sama).
    Hanya untuk menguji tampilan app sebelum checkpoint ada. Bukan prediksi."""
    h = int(hashlib.sha256(seed_text.encode() + img_bytes).hexdigest()[:8], 16)
    rng = np.random.default_rng(h)
    z = rng.normal(0, 1, n_classes)
    z[rng.integers(n_classes)] += rng.uniform(1.0, 5.0)  # kadang yakin, kadang tidak
    e = np.exp(z - z.max())
    return e / e.sum()


# ---------------------------------------------------------------- Grad-CAM
def _target_layer(model):
    """Conv2d terakhir yang keluarannya masih punya dimensi spasial > 1.
    (Di MobileNetV3 timm, conv_head ada SETELAH global pooling -> peta 1x1, jadi dilewati.)
    None untuk model tanpa conv di akhir (mis. ViT)."""
    import torch
    shapes = {}
    hooks = [mod.register_forward_hook(lambda m, i, o, n=name: shapes.__setitem__(n, o.shape))
             for name, mod in model.named_modules() if isinstance(mod, torch.nn.Conv2d)]
    with torch.no_grad():
        model(torch.zeros(1, 3, 224, 224, device=next(model.parameters()).device))
    for h in hooks:
        h.remove()
    spatial = [n for n, s in shapes.items() if len(s) == 4 and s[-1] > 1 and s[-2] > 1]
    # ViT: satu-satunya conv adalah patch_embed di AWAL jaringan; CAM dari situ menyesatkan.
    if not spatial or "patch_embed" in spatial[-1]:
        return None
    return dict(model.named_modules())[spatial[-1]]


def gradcam_overlay(model, img, class_idx, device="cpu"):
    """-> np.uint8 (224, 224, 3) overlay Grad-CAM untuk kelas class_idx, atau None bila tidak didukung.
    Versi ringkas untuk app; analisis Grad-CAM lengkap (Grad-CAM++, Score-CAM, LFR) ada di S4."""
    import torch
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from src import data

    stages = getattr(model, "stages", None)  # ConvNeXt: Conv2d terakhirnya depthwise, petanya tidak bermakna
    layer = stages[-1] if stages is not None else _target_layer(model)
    if layer is None:
        return None
    x = data.eval_transform()(img.convert("RGB"))[None].to(device)
    with GradCAM(model=model, target_layers=[layer]) as cam:
        heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(int(class_idx))])[0]
    rgb = np.asarray(img.convert("RGB").resize((data.SIZE, data.SIZE)), dtype=np.float32) / 255.0
    return show_cam_on_image(rgb, heat, use_rgb=True)
