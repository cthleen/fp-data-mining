"""Akses data. Pemilik: Cathleen (00_eda_split).

splits/{train,val,test}.csv, kolom: path,label,group   (group = leaf_id resmi atau segmen foto berurutan)
Versi data: TANPA augmentasi (55.448 citra), duplikat MD5 sudah dibuang. Augmentasi hanya untuk train.

Pakai:
    from data import load_split, data_dir, classes, LeafDataset, train_transform, eval_transform
    ds = LeafDataset(load_split("train"), train_transform())
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet, bukan dihitung dari data kita
SIZE = 224


def load_split(name):
    """name: 'train' | 'val' | 'test' -> DataFrame(path, label, group)."""
    return pd.read_csv(ROOT / "splits" / f"{name}.csv")


def classes():
    """39 nama kelas, urut abjad. Indeks di sini = indeks kolom probabilitas di semua skenario."""
    return sorted(load_split("train").label.unique())


def data_dir():
    """Folder citra. Diunduh dulu kalau belum ada; di Kaggle ke /kaggle/temp supaya tidak ikut jadi output."""
    base = Path("/kaggle/temp/data") if Path("/kaggle/working").exists() else ROOT / "data"
    d = base / "Plant_leave_diseases_dataset_without_augmentation"
    if not d.exists():
        base.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "download_data.py")], cwd=base.parent, check=True)
    return d


def train_transform(extra=()):
    """Augmentasi standar untuk train. extra: transform PIL tambahan sebelum augmentasi (mis. CLAHE)."""
    from torchvision import transforms as T
    return T.Compose([*extra,
                      T.RandomResizedCrop(SIZE, scale=(0.7, 1.0)),
                      T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(20),
                      T.ColorJitter(0.1, 0.1, 0.1),
                      T.ToTensor(), T.Normalize(MEAN, STD)])


def eval_transform(extra=()):
    """Untuk val/test: resize + normalisasi saja."""
    from torchvision import transforms as T
    return T.Compose([*extra, T.Resize((SIZE, SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])


class LeafDataset:
    """Dataset PyTorch dari DataFrame split. Label = indeks di classes()."""

    def __init__(self, df, transform, root=None):
        from PIL import Image
        self._open = Image.open
        root = Path(root) if root else data_dir()
        idx = {c: i for i, c in enumerate(classes())}
        self.paths = [root / p for p in df.path]
        self.y = df.label.map(idx).to_numpy()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with self._open(self.paths[i]) as im:
            img = im.convert("RGB")  # ada 1 PNG RGBA
        return self.transform(img), int(self.y[i])
