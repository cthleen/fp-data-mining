"""Akses data. Pemilik: Cathleen (00_eda_split).

splits/{train,val,test}.csv, kolom: path,label,group   (group = leaf_id resmi atau segmen foto berurutan)
Versi data: TANPA augmentasi (55.448 citra), duplikat MD5 sudah dibuang. Augmentasi hanya untuk train.

Pakai:
    from data import load_split, data_dir, classes, LeafDataset, train_transform, eval_transform
    ds = LeafDataset(load_split("train"), train_transform())
"""
import subprocess
import sys
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet, bukan dihitung dari data kita
SIZE = 224

# Nama kelas pada arsip Mendeley berbeda untuk kelas gray leaf spot.
DATASET_DIR_ALIASES = {
    "Corn___Cercospora_leaf_spot Gray_leaf_spot": "Corn___Cercospora",
}


def resolve_image_path(path, root=None):
    """Resolve path dari CSV split, termasuk nama folder yang berbeda di arsip dataset."""
    root = Path(root) if root is not None else data_dir()
    rel = Path(path)
    if not rel.parts:
        return root / rel
    actual_class = DATASET_DIR_ALIASES.get(rel.parts[0], rel.parts[0])
    return root / actual_class / Path(*rel.parts[1:])


def load_split(name):
    """name: 'train' | 'val' | 'test' -> DataFrame(path, label, group)."""
    if name not in {"train", "val", "test"}:
        raise ValueError("name harus salah satu dari: train, val, test")
    return pd.read_csv(ROOT / "splits" / f"{name}.csv")


def classes():
    """39 nama kelas, urut abjad. Indeks di sini = indeks kolom probabilitas di semua skenario."""
    return sorted(load_split("train").label.unique())


def data_dir():
    """Folder citra lengkap; unduh otomatis bila belum tersedia."""
    base = Path("/kaggle/temp/data") if Path("/kaggle/working").exists() else ROOT / "data"
    dataset_name = "Plant_leave_diseases_dataset_without_augmentation"
    override = os.getenv("FPDM_DATASET_DIR")
    candidates = ([Path(override).expanduser().resolve()] if override else []) + [
        base / dataset_name, ROOT / "src" / "Dataset" / dataset_name
    ]

    def missing_files(root):
        missing = []
        for split in ("train", "val", "test"):
            df = load_split(split)
            missing.extend(str(resolve_image_path(p, root)) for p in df.path
                           if not resolve_image_path(p, root).is_file())
        return missing

    for candidate in candidates:
        if candidate.is_dir() and not missing_files(candidate):
            return candidate

    base.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "download_data.py"), "--output", str(base)],
            cwd=ROOT, check=True, capture_output=True, text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Dataset tidak lengkap dan unduhan otomatis dari Mendeley gagal. "
            f"Pastikan internet aktif, atau atur FPDM_DATASET_DIR ke folder dataset yang lengkap. "
            f"Lokasi default: {base / dataset_name}. "
            f"Detail downloader: {(exc.stderr or exc.stdout or str(exc)).strip()}"
        ) from exc
    d = base / dataset_name
    missing = missing_files(d)
    if missing:
        raise FileNotFoundError(
            f"Dataset tidak lengkap di {d}: {len(missing)} file split hilang. "
            f"Contoh: {missing[0]}"
        )
    return d


PLANTDOC_URL = "https://codeload.github.com/pratikkayal/PlantDoc-Dataset/zip/refs/heads/master"
PLANTDOC_MAP = {  # folder PlantDoc -> kelas kita (28 kelas; sisanya tidak ada di PlantDoc)
    "Apple Scab Leaf": "Apple___Apple_scab", "Apple leaf": "Apple___healthy", "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot", "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Blueberry leaf": "Blueberry___healthy", "Cherry leaf": "Cherry___healthy",
    "Corn Gray leaf spot": "Corn___Cercospora_leaf_spot Gray_leaf_spot", "Corn leaf blight": "Corn___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn___Common_rust", "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight", "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy", "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew", "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight", "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot", "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus", "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato leaf": "Tomato___healthy", "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf black rot": "Grape___Black_rot", "grape leaf": "Grape___healthy",
}


def plantdoc():
    """PlantDoc (Singh dkk. 2020): foto lapangan berlatar asli, HANYA untuk uji eksternal (train+test-nya digabung).
    -> (DataFrame path,label ; folder root). Diunduh sekali dari GitHub (~1 GB)."""
    import urllib.request, zipfile
    from PIL import Image
    base = Path("/kaggle/temp/data") if Path("/kaggle/working").exists() else ROOT / "data"
    root = base / "external" / "PlantDoc-Dataset-master"
    if not root.exists() and (ROOT / "src" / "Dataset" / "external" / "PlantDoc-Dataset-master").exists():
        root = ROOT / "src" / "Dataset" / "external" / "PlantDoc-Dataset-master"
    if not root.exists():
        zp = base / "external" / "plantdoc.zip"
        zp.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(PLANTDOC_URL, zp)
        with zipfile.ZipFile(zp) as z:
            z.extractall(zp.parent)
        zp.unlink()
    rows = []
    for f in sorted(root.glob("*/*/*"), key=lambda p: p.as_posix()):
        if f.parent.name in PLANTDOC_MAP and f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            try:
                Image.open(f).verify()  # beberapa file rusak / bukan gambar
            except Exception:
                continue
            rows.append({"path": f.relative_to(root).as_posix(), "label": PLANTDOC_MAP[f.parent.name]})
    return pd.DataFrame(rows), root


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
        self.paths = [resolve_image_path(p, root) for p in df.path]
        self.y = df.label.map(idx).to_numpy()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with self._open(self.paths[i]) as im:
            img = im.convert("RGB")  # ada 1 PNG RGBA
        return self.transform(img), int(self.y[i])
