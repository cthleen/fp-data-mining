"""Gambar uji ganti latar (README S4, temuan XAI 1).

Gambar tempelan dibuat ulang persis seperti scripts/s4_explain.py (urutan acak latar dengan seed yang sama, dicek
lewat luas daun di scores.csv). Peta Grad-CAM diambil dari maps.npz, tidak dihitung ulang. Hanya CPU.

    python scripts/s4_background_swap_figure.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import s4_explain as X
from preprocessing_recipes import leaf_mask
from data import classes, data_dir, load_split

SEED = 42
RUNS = {"tanpa preprocessing": "efficientnet_b0-no_preprocessing-flat-seed42",
        "resep S1 (background_fda_ema)": "efficientnet_b0-background_fda_ema-flat-seed42"}
ROWS = 6
OUT = X.runlog.RESULTS / "s4" / "figures" / "background_swap_efficientnet_b0_flat.png"
EXPLAIN = X.runlog.RESULTS / "s4" / "explainability"

names = classes()
root = data_dir()
backgrounds = [root / p for p in load_split("val").query("label == 'Background_without_leaves'").path]


def short(name):
    plant, _, disease = name.partition("___")
    if not disease:
        return "latar tanpa daun"
    return f"{plant.split('_')[0]} {disease.replace('_', ' ')}"[:30]


def replay(run):
    """Ulangi urutan acak latar persis seperti s4_explain. -> {sample: (gambar asli, tempelan, masker tempelan)}."""
    folder = EXPLAIN / run
    samples = pd.read_csv(folder / "samples.csv")
    scores = pd.read_csv(folder / "scores.csv")
    maps = np.load(folder / "maps.npz")
    composite_rows = scores[(scores.target == "composite_predicted") & (scores.method == "grad_cam")].set_index("sample")
    rng = np.random.default_rng(SEED)
    rebuilt, checked = {}, []
    for sample in samples.itertuples():
        if sample.dataset != "plantvillage":
            continue
        image = X.load_rgb(root / sample.path)
        if leaf_mask(np.asarray(image)) is None:
            continue
        background = X.load_rgb(backgrounds[rng.integers(len(backgrounds))])
        composite, composite_mask = X.composite_on_background(image, background)
        if composite is None:
            continue
        if sample.sample in composite_rows.index:
            checked.append(abs(float(composite_mask.mean()) - composite_rows.loc[sample.sample, "leaf_area"]))
        rebuilt[sample.sample] = (image, composite, composite_mask)
    assert set(rebuilt) == set(composite_rows.index), (run, len(rebuilt), len(composite_rows))
    print(run, "rekonstruksi", len(rebuilt), "selisih luas daun maks", max(checked))
    return samples, scores, maps, composite_rows, rebuilt


data = {label: replay(run) for label, run in RUNS.items()}

# Gambar yang ditebak benar di latar asli oleh kedua model, dipilih acak satu per tanaman (tidak dipilih manual).
frames = []
for label, (samples, scores, maps, composite_rows, rebuilt) in data.items():
    ok = samples[(samples.dataset == "plantvillage") & (samples.outcome == "correct") & samples["sample"].isin(rebuilt)]
    frames.append(ok.set_index("path")["sample"].rename(label))
shared = pd.concat(frames, axis=1, join="inner").reset_index()
shared["plant"] = shared.path.str.split("___").str[0]
shared = shared[shared.plant != "Background_without_leaves"]
shuffled = shared.sample(frac=1, random_state=SEED)
first_per_plant = shuffled.drop_duplicates("plant")
rest = shuffled.drop(first_per_plant.index)
picked = [row for _, row in pd.concat([first_per_plant, rest]).head(ROWS).iterrows()]
print("gambar bersama", len(shared), "tanaman", shared.plant.nunique())


def overlay(ax, image, saliency, mask=None):
    ax.imshow(image)
    big = np.asarray(Image.fromarray(saliency.astype(np.float32)).resize((X.SIZE, X.SIZE), Image.BILINEAR))
    if big.max() > 0:
        ax.imshow(big / big.max(), cmap="jet", alpha=0.45, vmin=0, vmax=1)
    if mask is not None:
        ax.contour(mask.astype(float), levels=[0.5], colors="white", linewidths=0.8)
    ax.set_xticks([]); ax.set_yticks([])


columns = ["Gambar asli"] + [f"{label}\n{where}" for label in RUNS for where in ("latar asli", "latar baru")]
fig, axes = plt.subplots(ROWS, 5, figsize=(13, 3.25 * ROWS))
for row, pick in enumerate(picked):
    true_name = names[pd.read_csv(EXPLAIN / RUNS[list(RUNS)[0]] / "samples.csv")
                      .set_index("sample").loc[pick[list(RUNS)[0]], "label"]]
    first = True
    for col_group, (label, (samples, scores, maps, composite_rows, rebuilt)) in enumerate(data.items()):
        sample = int(pick[label])
        image, composite, composite_mask = rebuilt[sample]
        if first:
            axes[row, 0].imshow(image); axes[row, 0].set_xticks([]); axes[row, 0].set_yticks([])
            axes[row, 0].set_xlabel(f"label: {short(true_name)}", fontsize=8.5)
            first = False
        own = scores[(scores["sample"] == sample) & (scores.target == "predicted") & (scores.method == "grad_cam")].iloc[0]
        swap = composite_rows.loc[sample]
        ax_original, ax_swap = axes[row, 1 + 2 * col_group], axes[row, 2 + 2 * col_group]
        original_mask = leaf_mask(np.asarray(image)) > 0
        overlay(ax_original, image, maps[f"{sample}/predicted/grad_cam"], original_mask)
        ax_original.set_xlabel(f"benar | di daun {own.leaf_attention:.0%}", fontsize=8.5)
        overlay(ax_swap, composite, maps[f"{sample}/composite_predicted/grad_cam"], composite_mask)
        verdict = "benar" if bool(swap.composite_correct) else "salah"
        guess = short(names[int(swap.target_class)])
        ax_swap.set_xlabel(f"{verdict}: {guess}\ndi daun {swap.composite_leaf_attention:.0%}", fontsize=8.5,
                           color="black" if verdict == "benar" else "#b00020")
for col, title in enumerate(columns):
    axes[0, col].set_title(title, fontsize=9.5)
fig.suptitle("Uji ganti latar, EfficientNet-B0 flat, Grad-CAM. Daun sama, hanya latarnya diganti. "
             "Garis putih = tepi daun", fontsize=10.5)
fig.text(0.5, 0.005, "Dipilih acak (seed 42, sebisa mungkin beda tanaman) dari gambar PlantVillage test yang ditebak benar "
         "oleh kedua model di latar asli.\nLatar baru diambil acak dari foto Background_without_leaves split val, terpisah untuk tiap model.",
         ha="center", fontsize=8.5)
fig.tight_layout(rect=(0, 0.03, 1, 0.975), h_pad=2.4)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=110)
print("tersimpan", OUT, [p.path for p in picked])
