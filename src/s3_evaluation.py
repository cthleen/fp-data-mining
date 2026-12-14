"""Manifest dan skor uji lintas dataset untuk eksperimen S3."""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score

from data import SIZE, plantdoc
from field_evaluation import NUMBER_OF_VIEWS, MultiViewDataset


EXTERNAL_CLASSES = {"plantdoc": 28, "plantwild": 21, "pp2020": 3}


def load_benchmark(name, external_root, class_names):
    """Ambil baris berlabel dalam urutan evaluasi S1, dengan indeks kelas PlantVillage."""
    if name == "plantdoc":
        frame, root = plantdoc()
    elif name == "plantwild":
        root = Path(external_root) / "plantwild_v2"
        mapping = json.loads((root / "map.json").read_text(encoding="utf-8"))["map"]
        rows = [(path.relative_to(root).as_posix(), mapping[path.parent.name])
                for path in sorted(root.glob("*/*"))
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
                and path.parent.name in mapping]
        frame = pd.DataFrame(rows, columns=["path", "label"])
    elif name == "pp2020":
        root = Path(external_root) / "pp2020" / "images"
        source = pd.read_csv(root.parent / "train.csv")
        mapping = {"healthy": "Apple___healthy", "rust": "Apple___Cedar_apple_rust", "scab": "Apple___Apple_scab"}
        rows = [(f"{row.image_id}.jpg", label) for row in source.itertuples()
                for column, label in mapping.items() if getattr(row, column) == 1]
        frame = pd.DataFrame(rows, columns=["path", "label"])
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
