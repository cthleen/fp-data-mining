"""Catat hasil run. Satu run = satu folder results/<scenario>/<run>/ (tidak ada file bersama -> tidak ada konflik git).

Alur: start_run -> (log_epoch tiap epoch) -> save_run.  Di akhir proyek: merge() membuat leaderboard + best.json.
W&B opsional: aktif hanya bila env WANDB_API_KEY ada.
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(os.getenv("FPDM_RESULTS", Path(__file__).resolve().parents[1] / "results"))
USE_WANDB = bool(os.getenv("WANDB_API_KEY"))


def start_run(scenario, name, cfg):
    if USE_WANDB:
        import wandb
        wandb.init(project="fp-data-mining", group=scenario, name=name, config=cfg, reinit=True)


def log_epoch(**kv):
    if USE_WANDB:
        import wandb
        wandb.log(kv)


def save_run(scenario, name, cfg, metrics, probs=None):
    """cfg wajib punya 'family' (arsitektur/metode). metrics berkunci val_*/test_* (lihat metrics.evaluate).
    probs: dict array, mis. {"val": (N,39), "test": (M,39)}; float disimpan sebagai float16."""
    d = RESULTS / scenario / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    (d / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if probs:
        arrs = {k: (np.asarray(v, dtype="float16") if np.issubdtype(np.asarray(v).dtype, np.floating) else np.asarray(v))
                for k, v in probs.items()}
        np.savez_compressed(d / "probs.npz", **arrs)  # git mengabaikan ini; hanya yang terbaik disalin ke results/best/
    if USE_WANDB:
        import wandb
        wandb.summary.update(metrics)
        wandb.finish()
    return d


def load_runs(results=RESULTS):
    rows = []
    for m in sorted(Path(results).glob("s*/*/metrics.json")):
        cfg_file = m.parent / "config.json"
        cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
        rows.append({"scenario": m.parent.parent.name, "run": m.parent.name,
                     "family": cfg.get("family", m.parent.name),
                     "checkpoint_url": cfg.get("checkpoint_url", ""),
                     **json.loads(m.read_text())})
    return pd.DataFrame(rows)


def merge(results=RESULTS, key="val_macro_f1"):
    """Tulis leaderboard.csv (semua run), best.json dan results/best/*.npz (terbaik per scenario+family).
    Dipilih dari VAL, bukan test."""
    results = Path(results)
    df = load_runs(results)
    if df.empty:
        return df, df
    df = df.sort_values(["scenario", key], ascending=[True, False])
    df.to_csv(results / "leaderboard.csv", index=False)
    best = df.loc[df.groupby(["scenario", "family"])[key].idxmax()]
    (results / "best").mkdir(exist_ok=True)
    for r in best.itertuples():
        src = results / r.scenario / r.run / "probs.npz"
        if src.exists():
            shutil.copy(src, results / "best" / f"{r.scenario}_{r.run}.npz")
    (results / "best.json").write_text(best.to_json(orient="records", indent=2))
    return df, best


if __name__ == "__main__":  # cek mandiri: python src/runlog.py
    import tempfile
    RESULTS = Path(tempfile.mkdtemp())
    p = {"val": np.random.rand(4, 3), "test": np.random.rand(4, 3), "y_test": np.array([0, 1, 2, 0])}
    save_run("s3", "convnext_seed1", {"family": "convnext"}, {"val_macro_f1": 0.90, "test_macro_f1": 0.89}, p)
    save_run("s3", "convnext_seed2", {"family": "convnext"}, {"val_macro_f1": 0.95, "test_macro_f1": 0.93}, p)
    save_run("s3", "mobilenet_seed1", {"family": "mobilenet"}, {"val_macro_f1": 0.88, "test_macro_f1": 0.90}, p)
    df, best = merge(RESULTS)
    assert len(df) == 3 and len(best) == 2
    assert best.set_index("family").loc["convnext", "run"] == "convnext_seed2"  # dipilih dari val, bukan test
    assert (RESULTS / "best" / "s3_convnext_seed2.npz").exists()
    assert np.load(RESULTS / "best" / "s3_convnext_seed2.npz")["y_test"].tolist() == [0, 1, 2, 0]
    print("runlog OK")
