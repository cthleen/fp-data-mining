# Skor uji eksternal S1 dari <run>_views.npz buatan s1_external_eval.py: 1 tampilan, TTA 8, TTA 8 + Sinkhorn.
# Pakai (dari akar repo): python scripts/s1_external_score.py . <plantwild|pp2020>   -> results/s1/external/<dataset>/scores.csv
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score
REPO, NAME = Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, str(REPO / "src")); from data import classes
C = classes(); K = len(C)
pf = pd.read_csv(REPO / "results/s1/external" / NAME / "paths.csv")
if NAME == "plantwild":
    MAP = json.load(open(REPO / "data/external/plantwild_v2/map.json", encoding="utf-8"))["map"]
    lab = pd.Series(pf.iloc[:, 0]).str.split("/").str[0].map(MAP)
else:
    lab = pf.label
y = lab.map({c: i for i, c in enumerate(C)}).to_numpy(); present = sorted(set(y))
only = np.zeros(K); only[present] = 1
apel = np.array([c.startswith("Apple___") for c in C], float)
def sink(Q, it=30):
    Z = Q[:, present] + 1e-9; Z /= Z.sum(1, keepdims=True)
    for _ in range(it): Z = Z / Z.sum(0, keepdims=True); Z /= Z.sum(1, keepdims=True)
    o = np.zeros_like(Q); o[:, present] = Z; return o
def sc(Q):
    pr = Q.argmax(1); rec = np.array([(pr[y == c] == c).mean() for c in present])
    return dict(acc=accuracy_score(y, pr), f1=f1_score(y, pr, labels=present, average="macro", zero_division=0),
                prec=precision_score(y, pr, labels=present, average="macro", zero_division=0), kelas_lt25=int((rec < .25).sum()), recall_min=rec.min())
rows = []
for f in sorted((REPO / "results/s1/external" / NAME).glob("*_views.npz")):
    run = f.name[:-len("_views.npz")]; V = np.load(f)["p"].astype(np.float32)
    P = V.mean(0) * only; P /= P.sum(1, keepdims=True)
    fam = run.split("_seed")[0]
    extra = []
    if NAME == "pp2020":  # kelas yang boleh ditebak: 4 kelas apel (termasuk Black rot yang tidak ada di data)
        Pa = V.mean(0) * apel; Pa /= Pa.sum(1, keepdims=True); extra = [("TTA 8 + 4 kelas apel", Pa)]
    for cara, Q in [("1 tampilan + kelas dibatasi", V[0] * only), ("TTA 8 + kelas dibatasi", P), ("TTA 8 + sinkhorn", sink(P))] + extra:
        rows.append(dict(fam=fam, run=run, cara=cara, **sc(Q)))
r = pd.DataFrame(rows); r.round(4).to_csv(REPO / "results/s1/external" / NAME / "scores.csv", index=False)
pd.set_option("display.width", 220)
g = r.groupby(["fam", "cara"])[["acc", "f1", "prec", "kelas_lt25"]].agg(["mean", "std"]).round(3)
print(f"{NAME}: {len(y)} foto, {len(present)} kelas"); print(g.to_string())
