"""Akses data. Pemilik: Cathleen (00_eda_split).

splits/{train,val,test}.csv, kolom: path,label,group   (group = leaf_id resmi atau klaster near-duplicate)
Versi data: TANPA augmentasi (55.448 citra), duplikat MD5 sudah dibuang. Augmentasi hanya untuk train.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_split(name):
    """name: 'train' | 'val' | 'test' -> DataFrame(path, label, group)."""
    return pd.read_csv(ROOT / "splits" / f"{name}.csv")


# TODO (Cathleen): Dataset PyTorch + transform (resize 224, normalisasi ImageNet; augmentasi train saja)
