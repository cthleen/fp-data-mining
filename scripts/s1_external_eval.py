# Uji eksternal S1: PlantWild v2 (21 kelas) dan Plant Pathology 2020 (apel, 3 kelas). Tidak ada yang dilatih dengan data ini.
# Pakai (dari akar repo): python scripts/s1_external_eval.py . <plantwild|pp2020> run1,run2,...
# Syarat: checkpoints/<run>.pt, dan datanya sudah ada di
#   data/external/plantwild_v2/<kelas>/*.jpg + map.json ({"map": {nama kelas PlantWild: nama kelas kita}}), dari HF uqtwei2/PlantWild (plantwild_v2.zip)
#   data/external/pp2020/{train.csv, images/}, dari Kaggle plant-pathology-2020-fgvc7 (aturan kompetisi harus disetujui dulu)
# Hasil: results/s1/external/<dataset>/<run>_views.npz, lalu skor dengan scripts/s1_external_score.py
# Uji eksternal generik: TTA 8 tampilan, tebakan dibatasi ke kelas yang ada di dataset. Cache probabilitas per model.
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, timm
from PIL import Image
REPO, NAME = Path(sys.argv[1]), sys.argv[2]; models = sys.argv[3].split(",")
sys.path.insert(0, str(REPO / "src"))
from data import classes, MEAN, STD
from torchvision import transforms as T
torch.set_num_threads(16); C = classes(); K = len(C)
if NAME == "plantwild":
    root = REPO / "data/external/plantwild_v2"; MAP = json.load(open(root / "map.json", encoding="utf-8"))["map"]
    rows = []
    for f in sorted(root.glob("*/*")):
        if f.suffix.lower() in {".jpg", ".jpeg", ".png"} and f.parent.name in MAP: rows.append((f"{f.parent.name}/{f.name}", MAP[f.parent.name]))
    df = pd.DataFrame(rows, columns=["path", "label"])
if NAME == "pp2020":
    root = REPO / "data/external/pp2020/images"; t = pd.read_csv(REPO / "data/external/pp2020/train.csv")
    M = {"healthy": "Apple___healthy", "rust": "Apple___Cedar_apple_rust", "scab": "Apple___Apple_scab"}  # multiple_diseases dilewati
    df = pd.DataFrame([(f"{r.image_id}.jpg", M[k]) for r in t.itertuples() for k in M if getattr(r, k) == 1], columns=["path", "label"])
y = df.label.map({c: i for i, c in enumerate(C)}).to_numpy(); present = sorted(set(y))
norm = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
def views(im):
    w, h = im.size; s, cw, ch = min(w, h), int(w * .6), int(h * .6)
    v = [im, im.transpose(Image.FLIP_LEFT_RIGHT), im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)),
         im.crop((int(w * .2), int(h * .2), int(w * .2) + cw, int(h * .2) + ch))]
    return v + [im.crop((x, yy, x + cw, yy + ch)) for x in (0, w - cw) for yy in (0, h - ch)]
OUT = REPO / "results/s1/external" / NAME; OUT.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT / "paths.csv", index=False)
for name in models:
    f = OUT / f"{name}_views.npz"
    if f.exists(): continue
    m = timm.create_model("efficientnet_b0", pretrained=False, num_classes=K); m.load_state_dict(torch.load(REPO / "checkpoints" / f"{name}.pt", map_location="cpu")); m.eval()
    P, t0 = [], time.time()
    with torch.no_grad():
        for i, p in enumerate(df.path):
            try:
                with Image.open(root / p) as im: v = views(im.convert("RGB"))
            except Exception as e:
                v = [Image.new("RGB", (224, 224))] * 8
            P.append(m(torch.stack([norm(x.resize((224, 224))) for x in v])).softmax(1).numpy().astype(np.float16))
            if i % 500 == 0: print(name, i, len(df), f"{time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(f, p=np.stack(P).transpose(1, 0, 2))  # (tampilan, citra, kelas)
print("selesai")
