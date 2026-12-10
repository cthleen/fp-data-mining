"""S4 machine learning: fitur beku MobileNetV3-Large + tiga classifier terbaik S2, dengan empat struktur klasifikasi
dan empat kondisi data.

Protokol data latih mengikuti S2: 100 gambar per kelas diambil acak dari split train (seed sama dengan run).
Val dan test memakai split PlantVillage penuh (S2 juga mengambil sampel 100 per kelas di val dan test).

Kondisi data untuk ML. Classifier ML tidak punya epoch, jadi tiap resep S1 diterapkan dengan membuat beberapa versi
teraugmentasi dari setiap gambar latih, lalu fiturnya diekstrak:
- no_preprocessing: 1 tampilan bersih per gambar (persis protokol S2).
- background_fda, multi_leaf_background_fda: 3 tampilan teraugmentasi per gambar.
- background_fda_ema: 6 tampilan per gambar. Jumlahnya dua kali lipat, meniru 12 epoch lawan 6 epoch di DL.
  EMA tidak punya padanan di ML, jadi kondisi ini hanya berbeda dari background_fda pada jumlah tampilan.

Struktur:
- flat: satu classifier 39 kelas.
- hierarchical: classifier tanaman, lalu satu classifier lokal per tanaman (hanya data tanaman itu).
- multi_task: classifier tanaman dan classifier penyakit yang terpisah, p(kelas) sebanding dengan p(tanaman) x p(penyakit).
- conditional: classifier penyakit menerima fitur + one-hot tanaman (tanaman benar saat latih, semua tanaman saat
  prediksi), p(kelas) = p(tanaman) x p(penyakit / tanaman).

Pakai (dari akar repo):
    python scripts/s4_train_machine_learning.py --condition background_fda --seed 42
Hasil: results/s4/machine_learning/<classifier>-<kondisi>-<struktur>-seed<seed>/
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import timm
import torch
from joblib import Parallel, delayed
from sklearn.base import clone
from torch.utils.data import DataLoader

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))
import runlog  # noqa: E402
from data import LeafDataset, classes, data_dir, eval_transform, load_split, plantdoc  # noqa: E402
from field_evaluation import MultiViewDataset, plantdoc_parts, plantdoc_scores, plantvillage_scores  # noqa: E402
from label_hierarchy import LabelHierarchy  # noqa: E402
from machine_learning_structures import CLASSIFIERS, StructuredClassifier, make_classifier, one_hot  # noqa: E402
from preprocessing_recipes import DATA_CONDITIONS, build_train_transform  # noqa: E402
from system_info import compute_environment  # noqa: E402

FEATURE_EXTRACTOR = "mobilenetv3_large_100.ra_in1k"  # sama dengan S2
IMAGES_PER_CLASS = 100
VIEWS_PER_IMAGE = {"no_preprocessing": 1, "background_fda": 3, "multi_leaf_background_fda": 3, "background_fda_ema": 6}
STRUCTURES = ("flat", "hierarchical", "multi_task", "conditional")
SMOKE_TEST = os.getenv("FPDM_SMOKE") == "1"
torch.set_num_threads(4)  # server dipakai bersama: batasi thread CPU proses utama
CHECKPOINTS = Path(os.getenv("FPDM_CHECKPOINTS", REPOSITORY / "checkpoints"))
FEATURE_CACHE = Path(os.getenv("FPDM_FEATURES", REPOSITORY / "features"))


def sample_training_images(train_frame, seed):
    """Protokol S2: 100 gambar per kelas, acak dengan seed."""
    return pd.concat([group.sample(n=min(len(group), IMAGES_PER_CLASS), random_state=seed)
                      for _, group in train_frame.groupby("label", sort=False)], ignore_index=True)


@torch.no_grad()
def extract_features(extractor, dataset, device, multi_view=False, batch_size=128, workers=16):
    batches = []
    for batch in DataLoader(dataset, batch_size, num_workers=workers, pin_memory=device == "cuda"):
        images = batch[0] if isinstance(batch, (list, tuple)) else batch
        if multi_view:
            count, views = images.shape[:2]
            images = images.flatten(0, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            features = extractor(images.to(device, non_blocking=True)).float()
        if multi_view:
            features = features.view(count, views, -1).transpose(0, 1)
        batches.append(features.cpu())
    return torch.cat(batches, dim=1 if multi_view else 0).numpy()


def cached(path, compute):
    if path.exists():
        return np.load(path)
    values = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, values.astype(np.float32))
    return values


def fit_one(classifier_name, part, features, targets, seed):
    started = time.time()
    model = clone(make_classifier(classifier_name, seed)).fit(features, targets)
    return classifier_name, part, model, time.time() - started


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=DATA_CONDITIONS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=20)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scenario_folder = "s4_smoke" if SMOKE_TEST else "s4"
    results_root = runlog.RESULTS / scenario_folder / "machine_learning"
    names = {(c, s): f"{c}-{args.condition}-{s}-seed{args.seed}" for c in CLASSIFIERS for s in STRUCTURES}
    if all((results_root / n / "metrics.json").exists() for n in names.values()):
        print("semua run sudah selesai, dilewati")
        return

    hierarchy = LabelHierarchy()
    class_names = classes()
    to_index = {name: index for index, name in enumerate(class_names)}
    image_root = data_dir()
    train_frame, val_frame, test_frame = (load_split(part) for part in ("train", "val", "test"))
    plantdoc_frame, plantdoc_root = plantdoc()
    images_per_class = IMAGES_PER_CLASS
    if SMOKE_TEST:
        val_frame, test_frame = (frame.groupby("label").head(3) for frame in (val_frame, test_frame))
        plantdoc_frame = plantdoc_frame.groupby("label").head(2)
    training_images = sample_training_images(train_frame, args.seed)
    if SMOKE_TEST:
        training_images = training_images.groupby("label").head(6)
    cache = FEATURE_CACHE / scenario_folder

    extractor = timm.create_model(FEATURE_EXTRACTOR, pretrained=True, num_classes=0).to(device).eval()
    timer = time.time()
    val_features = cached(cache / "val.npy", lambda: extract_features(
        extractor, LeafDataset(val_frame, eval_transform(), image_root), device))
    test_features = cached(cache / "test.npy", lambda: extract_features(
        extractor, LeafDataset(test_frame, eval_transform(), image_root), device))
    plantdoc_features = cached(cache / "plantdoc_views.npy", lambda: extract_features(
        extractor, MultiViewDataset([plantdoc_root / p for p in plantdoc_frame.path]), device, multi_view=True))

    views = VIEWS_PER_IMAGE[args.condition]
    if args.condition == "no_preprocessing":
        train_transform = eval_transform()
    else:
        background_paths = [image_root / p for p in train_frame[train_frame.label == "Background_without_leaves"].path]
        foliage_paths = [image_root / p for p in train_frame[train_frame.label != "Background_without_leaves"].path]
        train_transform = build_train_transform(args.condition, background_paths, foliage_paths)
    train_parts = []
    for view in range(views):
        def compute(view=view):
            torch.manual_seed(args.seed * 1000 + view)  # tiap tampilan mendapat augmentasi acak yang berbeda
            return extract_features(extractor, LeafDataset(training_images, train_transform, image_root), device)
        train_parts.append(cached(cache / f"train-{args.condition}-seed{args.seed}-view{view}.npy", compute))
    train_features = np.concatenate(train_parts)
    train_labels = np.tile(training_images.label.map(to_index).to_numpy(), views)
    extraction_seconds = time.time() - timer
    del extractor
    torch.cuda.empty_cache()

    train_plants = hierarchy.plant_labels(train_labels)
    train_diseases = hierarchy.disease_labels(train_labels)
    conditional_features = np.hstack([train_features, one_hot(train_plants, hierarchy.num_plants)])
    tasks = []
    for classifier_name in CLASSIFIERS:
        tasks += [(classifier_name, "flat", train_features, train_labels),
                  (classifier_name, "plant", train_features, train_plants),
                  (classifier_name, "disease", train_features, train_diseases),
                  (classifier_name, "conditional_disease", conditional_features, train_diseases)]
        for plant_index in range(hierarchy.num_plants):
            members = np.where(hierarchy.plant_of_class == plant_index)[0]
            if len(members) > 1:
                keep = train_plants == plant_index
                local_labels = np.searchsorted(members, train_labels[keep])
                tasks.append((classifier_name, f"local_{plant_index}", train_features[keep], local_labels))
    print(f"{args.condition} seed{args.seed}: {len(train_features)} vektor latih, {len(tasks)} fit classifier", flush=True)
    timer = time.time()
    # tugas SVM paling lama, jadi dijalankan duluan
    order = sorted(tasks, key=lambda t: (t[0] != "svm_rbf", -len(t[2])))
    fitted_list = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(fit_one)(name, part, features, targets, args.seed) for name, part, features, targets in order)
    fitting_seconds = time.time() - timer
    fitted = {}
    fit_seconds = {}
    for classifier_name, part, model, seconds in fitted_list:
        fitted.setdefault(classifier_name, {})[part] = model
        fit_seconds.setdefault(classifier_name, {})[part] = seconds

    environment = compute_environment()
    val_labels = val_frame.label.map(to_index).to_numpy()
    test_labels = test_frame.label.map(to_index).to_numpy()
    plantdoc_labels = plantdoc_frame.label.map(to_index).to_numpy()
    parts = plantdoc_parts(plantdoc_frame)
    for classifier_name in CLASSIFIERS:
        for structure in STRUCTURES:
            used = {"flat": ["flat"], "hierarchical": ["plant"] + [p for p in fitted[classifier_name] if p.startswith("local_")],
                    "multi_task": ["plant", "disease"], "conditional": ["plant", "conditional_disease"]}[structure]
            model = StructuredClassifier(structure, hierarchy, {p: fitted[classifier_name][p] for p in used})
            timer = time.time()
            val_probabilities = model.predict_proba(val_features)
            test_probabilities = model.predict_proba(test_features)
            plantdoc_view_probabilities = np.stack([model.predict_proba(v) for v in plantdoc_features])
            scores = {**plantvillage_scores(val_labels, val_probabilities, hierarchy, "val"),
                      **plantvillage_scores(test_labels, test_probabilities, hierarchy, "test"),
                      **plantdoc_scores(plantdoc_labels, plantdoc_view_probabilities, parts, hierarchy),
                      "fit_cpu_seconds": float(sum(fit_seconds[classifier_name][p] for p in used)),
                      "prediction_seconds": time.time() - timer}
            config = {"family": f"machine_learning/{classifier_name}/{structure}", "pipeline": "machine_learning",
                      "classifier": classifier_name, "structure": structure, "condition": args.condition,
                      "s1_run": DATA_CONDITIONS[args.condition]["s1_run"], "feature_extractor": FEATURE_EXTRACTOR,
                      "images_per_class": images_per_class, "views_per_image": views,
                      "training_vectors": int(len(train_features)), "seed": args.seed,
                      "hyperparameters": str(make_classifier(classifier_name, args.seed)),
                      "classifiers_used": used, "feature_extraction_seconds": extraction_seconds,
                      "parallel_fitting_wall_seconds": fitting_seconds, "compute_environment": environment}
            name = names[(classifier_name, structure)]
            runlog.save_run(f"{scenario_folder}/machine_learning", name, config, scores, {
                "val": val_probabilities, "test": test_probabilities, "y_val": val_labels, "y_test": test_labels,
                "plantdoc_views": plantdoc_view_probabilities, "y_plantdoc": plantdoc_labels})
            # classifier selalu disimpan (dipakai XAI occlusion dan S5)
            (CHECKPOINTS / scenario_folder / "machine_learning").mkdir(parents=True, exist_ok=True)
            joblib.dump(model, CHECKPOINTS / scenario_folder / "machine_learning" / f"{name}.joblib", compress=3)
            print(name, {k: round(v, 4) for k, v in scores.items() if k.endswith(("macro_f1", "plant_acc"))}, flush=True)


if __name__ == "__main__":
    main()
