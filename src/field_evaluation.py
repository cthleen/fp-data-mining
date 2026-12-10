"""Evaluasi bersama S4 untuk model deep learning dan machine learning.

- PlantVillage val/test: metrics.evaluate (39 kelas), ditambah akurasi tanaman dan akurasi penyakit.
- PlantDoc (foto lapangan, 28 kelas yang sama): folder train PlantDoc = dev, folder test = test, sama dengan S1.
  Prediksi memakai TTA 8 tampilan dan tebakan dibatasi ke 28 kelas yang ada di PlantDoc.
- Jenis kesalahan: tanaman salah, atau tanaman benar tetapi penyakit salah.
"""
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score
from torchvision import transforms as T

import metrics
from data import MEAN, SIZE, STD

NUMBER_OF_VIEWS = 8


def eight_views(image):
    """Utuh, flip, potongan tengah persegi, tengah 60%, dan empat sudut 60% (sama dengan S1)."""
    width, height = image.size
    side, crop_width, crop_height = min(width, height), int(width * .6), int(height * .6)
    views = [image, image.transpose(Image.FLIP_LEFT_RIGHT),
             image.crop(((width - side) // 2, (height - side) // 2, (width + side) // 2, (height + side) // 2)),
             image.crop((int(width * .2), int(height * .2), int(width * .2) + crop_width, int(height * .2) + crop_height))]
    views += [image.crop((left, top, left + crop_width, top + crop_height))
              for left in (0, width - crop_width) for top in (0, height - crop_height)]
    return views


class MultiViewDataset(torch.utils.data.Dataset):
    """-> tensor (8, 3, 224, 224) per foto."""

    def __init__(self, paths):
        self.paths = list(paths)
        self.normalize = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            views = eight_views(image.convert("RGB"))
        return torch.stack([self.normalize(view.resize((SIZE, SIZE))) for view in views])


def plantdoc_parts(plantdoc_frame):
    """'dev' untuk foto dari folder train PlantDoc, 'test' untuk folder test."""
    return plantdoc_frame.path.str.split("/").str[0].map({"train": "dev", "test": "test"}).to_numpy()


def restrict_to_classes(probabilities, allowed_classes):
    allowed = np.zeros(probabilities.shape[1])
    allowed[allowed_classes] = 1
    restricted = probabilities * allowed
    return restricted / np.clip(restricted.sum(1, keepdims=True), 1e-12, None)


def hierarchy_scores(labels, probabilities, hierarchy, prefix):
    """Akurasi tanaman, akurasi penyakit, dan jenis kesalahan dari prediksi 39 kelas."""
    predictions = probabilities.argmax(1)
    true_plant, predicted_plant = hierarchy.plant_labels(labels), hierarchy.plant_labels(predictions)
    true_disease, predicted_disease = hierarchy.disease_labels(labels), hierarchy.disease_labels(predictions)
    plant_correct = true_plant == predicted_plant
    disease_correct = true_disease == predicted_disease
    return {f"{prefix}_plant_acc": float(plant_correct.mean()),
            f"{prefix}_disease_acc": float(disease_correct.mean()),
            f"{prefix}_error_wrong_plant": float((~plant_correct).mean()),
            f"{prefix}_error_right_plant_wrong_disease": float((plant_correct & ~disease_correct).mean())}


def plantvillage_scores(labels, probabilities, hierarchy, prefix):
    return {**metrics.evaluate(labels, probabilities, prefix), **hierarchy_scores(labels, probabilities, hierarchy, prefix)}


def plantdoc_scores(labels, view_probabilities, parts, hierarchy):
    """view_probabilities: (8, N, 39). Skor dev dan test untuk 1 tampilan dan untuk TTA 8 + 28 kelas."""
    present_classes = sorted(set(labels.tolist()))
    settings = {"single_view": restrict_to_classes(view_probabilities[0], present_classes),
                "tta8": restrict_to_classes(view_probabilities.mean(0), present_classes)}
    scores = {}
    for setting, probabilities in settings.items():
        for part in ("dev", "test"):
            keep = parts == part
            y, p = labels[keep], probabilities[keep]
            prefix = f"plantdoc_{part}" + ("" if setting == "tta8" else "_single_view")
            prediction = p.argmax(1)
            scores[f"{prefix}_acc"] = float(accuracy_score(y, prediction))
            scores[f"{prefix}_macro_f1"] = float(f1_score(y, prediction, labels=present_classes, average="macro",
                                                          zero_division=0))
            scores[f"{prefix}_macro_prec"] = float(precision_score(y, prediction, labels=present_classes,
                                                                   average="macro", zero_division=0))
            if setting == "tta8":
                scores.update(hierarchy_scores(y, p, hierarchy, prefix))
    return scores
