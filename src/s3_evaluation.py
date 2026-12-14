"""Manifest dan skor uji lintas dataset untuk eksperimen S3."""
import hashlib
import json
import shutil
import urllib.request
import warnings
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score

from data import SIZE, plantdoc
from field_evaluation import NUMBER_OF_VIEWS, MultiViewDataset


EXTERNAL_CLASSES = {"plantdoc": 28, "plantwild": 21, "pp2020": 3}
KAGGLE_INPUT = Path("/kaggle/input")
PLANTWILD_DEFAULT_MAP = Path(__file__).with_name("s3_plantwild_v2_map.json")
PLANTWILD_URL = (
    "https://huggingface.co/datasets/uqtwei2/PlantWild/resolve/"
    "527a72eb8f00c95e41698bb09d982c7d4625dce3/plantwild_v2.zip"
)
PLANTWILD_ARCHIVE_SHA256 = "5c3fd0c6ecf9a346c9d2dd03ff47769c71e581eb1170a68477d718ab43cfee5b"
PLANTWILD_DEFAULT_MANIFEST_SHA256 = "f813b055454db9ebc220ed89572d39f27a413d3e6dbcf1026b1d19c594faf805"


def manifest_sha256(frame):
    """Hash urutan gambar dan label yang benar-benar dievaluasi."""
    csv_text = frame[["path", "label"]].to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(csv_text.encode("utf-8")).hexdigest()


def _plantwild_root(external_root, data_root):
    root = external_root / "plantwild_v2"
    source = Path(data_root).expanduser() if data_root is not None else external_root / "plantwild_v2.zip"
    if source.is_dir():
        return source
    if data_root is not None and not source.is_file():
        raise FileNotFoundError(f"PLANTWILD_ROOT harus menunjuk direktori citra atau ZIP asli. Path: {source}")
    if root.is_dir():
        return root

    external_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=external_root) as staging:
        staging = Path(staging)
        archive = source if source.is_file() else staging / "plantwild_v2.zip"
        if not archive.is_file():
            print("Mengunduh PlantWild v2 dari arsip resmi (1,64 GB) ...", flush=True)
            with urllib.request.urlopen(PLANTWILD_URL, timeout=90) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output, 1 << 20)
        with archive.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != PLANTWILD_ARCHIVE_SHA256:
            raise ValueError(f"SHA-256 {archive.name} berbeda dari rilis resmi PlantWild v2.")
        with zipfile.ZipFile(archive) as images:
            images.extractall(staging)
        try:
            (staging / root.name).rename(root)
        except FileExistsError:
            if not root.is_dir():
                raise
    return root


def _plantwild_manifest(root, label_map, reference_manifest):
    if reference_manifest is not None:
        path = Path(reference_manifest).expanduser()
        frame = pd.read_csv(path, usecols=["path", "label"], dtype=str, keep_default_na=False)
        frame = frame[["path", "label"]]
        if any(Path(p).is_absolute() or ".." in Path(p).parts for p in frame.path):
            raise ValueError(f"Manifest PlantWild harus memakai path relatif terhadap {root}.")
        frame.attrs["manifest_source"] = "s1_paths_csv"
        return frame

    map_path = Path(label_map).expanduser() if label_map is not None else root / "map.json"
    if label_map is None and not map_path.is_file():
        map_path = PLANTWILD_DEFAULT_MAP
    mapping = json.loads(map_path.read_text(encoding="utf-8"))["map"]
    rows = [(path.relative_to(root).as_posix(), mapping[path.parent.name])
            for path in sorted(root.glob("*/*"))
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            and path.parent.name in mapping]
    frame = pd.DataFrame(rows, columns=["path", "label"])
    if map_path == PLANTWILD_DEFAULT_MAP:
        if manifest_sha256(frame) != PLANTWILD_DEFAULT_MANIFEST_SHA256:
            raise ValueError(f"Daftar gambar di {root} berbeda dari subset PlantWild v2 rilis resmi (2.624 foto). "
                             "Gunakan ZIP resmi atau PLANTWILD_MANIFEST dari S1 untuk memakai subset persis S1.")
        frame.attrs["manifest_source"] = "official_v2_s3_mapping"
    else:
        frame.attrs["manifest_source"] = "input_map_json"
    return frame


def _pp2020_folder(external_root, data_root):
    folder = Path(data_root).expanduser() if data_root is not None else external_root / "pp2020"
    if data_root is None and not folder.is_dir():
        slug = "plant-pathology-2020-fgvc7"
        candidates = (KAGGLE_INPUT / "competitions" / slug, KAGGLE_INPUT / slug)
        folder = next((path for path in candidates if path.is_dir()), folder)
    if not (folder / "train.csv").is_file() or not (folder / "images").is_dir():
        raise FileNotFoundError(f"Plant Pathology 2020 memerlukan train.csv dan folder images/ di {folder}. "
                                "Tambahkan kompetisi resmi sebagai input Kaggle atau isi PP2020_ROOT.")
    return folder


def load_benchmark(name, external_root, class_names, *, data_root=None, label_map=None, reference_manifest=None):
    """Ambil baris berlabel dalam urutan evaluasi S1, dengan indeks kelas PlantVillage."""
    external_root = Path(external_root).expanduser()
    if name == "plantdoc":
        frame, root = plantdoc()
        frame.attrs["manifest_source"] = "shared_plantdoc_loader"
    elif name == "plantwild":
        root = _plantwild_root(external_root, data_root)
        frame = _plantwild_manifest(root, label_map, reference_manifest)
    elif name == "pp2020":
        folder = _pp2020_folder(external_root, data_root)
        root = folder / "images"
        source = pd.read_csv(folder / "train.csv")
        mapping = {"healthy": "Apple___healthy", "rust": "Apple___Cedar_apple_rust", "scab": "Apple___Apple_scab"}
        rows = [(f"{row.image_id}.jpg", label) for row in source.itertuples()
                for column, label in mapping.items() if getattr(row, column) == 1]
        frame = pd.DataFrame(rows, columns=["path", "label"])
        frame.attrs["manifest_source"] = "kaggle_train_csv_s1_classes"
    else:
        raise ValueError(f"Dataset eksternal tidak dikenal: {name}")

    if frame.empty:
        raise ValueError(f"Tidak ada citra berlabel untuk {name} di {root}")
    labels = frame.label.map({label: i for i, label in enumerate(class_names)})
    if labels.isna().any():
        raise ValueError(f"{name}: label tanpa pasangan di PlantVillage: {frame.label[labels.isna()].unique()}")
    if labels.nunique() != EXTERNAL_CLASSES[name]:
        raise ValueError(f"{name}: ditemukan {labels.nunique()} kelas, diharapkan {EXTERNAL_CLASSES[name]} di {root}")
    if frame.path.duplicated().any():
        raise ValueError(f"{name}: ada path citra yang berulang")
    missing = next((root / path for path in frame.path if not (root / path).is_file()), None)
    if missing is not None:
        raise FileNotFoundError(f"{name}: citra tidak ditemukan: {missing}")
    return frame, root, labels.to_numpy(dtype=int)


class S1ExternalViews(MultiViewDataset):
    """PlantWild dan PP2020 mengikuti S1 yang mengganti citra rusak dengan citra hitam."""

    def __getitem__(self, index):
        try:
            return super().__getitem__(index)
        except FileNotFoundError:
            raise
        except OSError:
            warnings.warn(f"Citra rusak diganti citra hitam sesuai protokol S1: {self.paths[index]}")
            black = self.normalize(Image.new("RGB", (SIZE, SIZE)))
            return torch.stack([black] * NUMBER_OF_VIEWS)


def external_test_scores(name, labels, view_probs):
    """Metrik S1 untuk PlantWild v2 dan PP2020, dengan pembatasan kelas."""
    allowed = np.unique(labels)
    scores = {}
    for suffix, probabilities in (("", view_probs.mean(0)), ("_single_view", view_probs[0])):
        predicted = allowed[probabilities[:, allowed].argmax(1)]
        prefix = f"{name}_test{suffix}"
        scores[f"{prefix}_acc"] = float(accuracy_score(labels, predicted))
        scores[f"{prefix}_macro_f1"] = float(f1_score(labels, predicted, labels=allowed,
                                                      average="macro", zero_division=0))
        scores[f"{prefix}_macro_prec"] = float(precision_score(labels, predicted, labels=allowed,
                                                               average="macro", zero_division=0))
    return scores
