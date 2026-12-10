"""S4 XAI: Grad-CAM, Grad-CAM++, dan Score-CAM untuk model deep learning, occlusion untuk model machine learning.

Pemilihan gambar (per model, per label, per dataset):
- PlantVillage test (39 label) dan PlantDoc (28 label, foto lapangan).
- Untuk tiap label diambil acak hingga 3 gambar yang ditebak BENAR dan 3 yang ditebak SALAH oleh model itu.
  Kalau sebuah label punya kurang dari 3 gambar salah (umum di PlantVillage), semua yang ada diambil dan
  kekurangannya dicatat di samples.csv (kolom available_correct, available_wrong).
- Panel pembanding: satu set foto PlantDoc yang sama untuk SEMUA model (per label 2 benar dan 2 salah menurut model
  acuan efficientnet_b0-no_preprocessing-flat), supaya peta perhatian antarmodel bisa dibandingkan pada gambar yang sama.
Benar atau salah ditentukan dari tebakan pada gambar utuh (satu tampilan, yang juga dijelaskan oleh CAM). Di PlantDoc
tebakan dibatasi ke 28 kelas yang ada di PlantDoc.

Target CAM: kelas yang ditebak. Untuk gambar yang salah, CAM juga dihitung untuk kelas yang benar.

Model yang dijelaskan (seed 42, supaya muat dalam anggaran waktu): per backbone atau classifier, struktur flat pada
keempat kondisi data, ditambah keempat struktur pada no_preprocessing dan background_fda_ema. Total 10 model per
backbone atau classifier.

Ukuran kuantitatif tiap peta:
- leaf_attention: bagian energi peta yang jatuh di dalam masker daun (hanya PlantVillage, latar polos).
- composite_leaf_attention: daun dari gambar PlantVillage ditempel ke foto latar dari split val (tidak pernah dilihat
  saat latih), lalu diukur lagi dengan metode pertama (Grad-CAM, atau occlusion untuk ML). Model yang bergantung pada
  latar akan melihat ke luar daun.
- deletion_auc dan insertion_auc: piksel dihapus atau dimunculkan dari yang terpenting menurut peta, dalam 10 langkah.
  Deletion rendah dan insertion tinggi berarti peta itu benar-benar menunjuk bagian yang dipakai model.

Pakai (dari akar repo):
    python scripts/s4_explain.py --pipeline deep_learning --seed 42
    python scripts/s4_explain.py --pipeline machine_learning --seed 42
    python scripts/s4_explain.py --pipeline deep_learning --seed 42 --watch   # tunggu model baru sampai semua selesai
Hasil: results/s4/explainability/<run>/{samples.csv, maps.npz}
"""
import argparse
import json
import os

os.environ.setdefault("TQDM_DISABLE", "1")  # progress bar Score-CAM per gambar terlalu ramai di log
import random
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))
import runlog  # noqa: E402
from classification_structures import ClassScoreOutput, LeafDiseaseClassifier, cam_target  # noqa: E402
from data import MEAN, SIZE, STD, classes, data_dir, load_split, plantdoc  # noqa: E402
from field_evaluation import restrict_to_classes  # noqa: E402
from label_hierarchy import LabelHierarchy  # noqa: E402
from preprocessing_recipes import leaf_mask  # noqa: E402

SMOKE_TEST = os.getenv("FPDM_SMOKE") == "1"
SCENARIO = "s4_smoke" if SMOKE_TEST else "s4"
CHECKPOINTS = Path(os.getenv("FPDM_CHECKPOINTS", REPOSITORY / "checkpoints"))
SAMPLES_PER_OUTCOME = 3
PANEL_SAMPLES_PER_OUTCOME = 2
CONDITIONS_FOR_STRUCTURES = ("no_preprocessing", "background_fda_ema")
EXPECTED_MODELS_PER_PIPELINE = 30  # 3 backbone atau classifier x (4 kondisi flat + 3 struktur lain x 2 kondisi)
MAP_SIZE = 56  # peta disimpan dalam resolusi 56 x 56 (uint8) supaya ringkas
DELETION_STEPS = 10
REFERENCE_MODEL = "efficientnet_b0-no_preprocessing-flat"
DL_METHODS = ("grad_cam", "grad_cam_plus_plus", "score_cam")
NORMALIZE = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(4)  # server dipakai bersama: batasi thread CPU


def load_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB").resize((SIZE, SIZE))


def is_explained(run_name):
    """Model yang dijelaskan: flat di semua kondisi data, dan semua struktur di dua kondisi pembanding."""
    structure = next(s for s in ("flat", "hierarchical", "multi_task", "conditional") if f"-{s}-" in run_name)
    return structure == "flat" or any(f"-{c}-" in run_name for c in CONDITIONS_FOR_STRUCTURES)


def choose_samples(frame, labels, predictions, seed, tag, per_outcome=SAMPLES_PER_OUTCOME):
    """Per label: hingga per_outcome benar dan per_outcome salah, acak dengan seed."""
    rng = np.random.default_rng(seed)
    rows = []
    for label in sorted(set(labels.tolist())):
        for outcome, wanted in (("correct", predictions == labels), ("wrong", predictions != labels)):
            candidates = np.where((labels == label) & wanted)[0]
            picked = rng.choice(candidates, min(per_outcome, len(candidates)), replace=False)
            for index in picked:
                rows.append({"selection": tag, "row": int(index), "path": frame.path.iloc[index], "label": int(label),
                             "outcome": outcome, "available": int(len(candidates))})
    return pd.DataFrame(rows)


def composite_on_background(image, background):
    """Tempel daun (dari masker) pada latar baru, ukuran 70%, di tengah. -> (gambar, masker) atau (None, None)."""
    array = np.asarray(image)
    mask = leaf_mask(array)
    if mask is None:
        return None, None
    rows, cols = np.where(mask > 0)
    leaf = array[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    leaf_mask_crop = mask[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    scale = 0.7 * min(SIZE / leaf.shape[1], SIZE / leaf.shape[0])
    width, height = max(8, int(leaf.shape[1] * scale)), max(8, int(leaf.shape[0] * scale))
    leaf = np.asarray(Image.fromarray(leaf).resize((width, height)))
    leaf_mask_crop = np.asarray(Image.fromarray(leaf_mask_crop).resize((width, height))) > 127
    canvas = np.asarray(background).copy()
    full_mask = np.zeros((SIZE, SIZE), bool)
    top, left = (SIZE - height) // 2, (SIZE - width) // 2
    region = canvas[top:top + height, left:left + width]
    region[leaf_mask_crop] = leaf[leaf_mask_crop]
    full_mask[top:top + height, left:left + width] = leaf_mask_crop
    return Image.fromarray(canvas), full_mask


def attention_inside(saliency, mask):
    saliency = np.clip(saliency, 0, None)
    return float((saliency * mask).sum() / max(saliency.sum(), 1e-8))


class Scorer:
    """Probabilitas kelas target untuk sekumpulan gambar (tensor ternormalisasi), deep learning atau ML."""

    def __init__(self, probabilities_of):
        self.probabilities_of = probabilities_of

    def __call__(self, images, targets):
        probabilities = self.probabilities_of(images)
        return probabilities[np.arange(len(targets)), targets]


def deletion_insertion(scorer, image_tensor, saliency, target, allowed=None):
    """AUC kurva deletion dan insertion (10 langkah). Piksel yang dihapus diganti nilai 0 (rata-rata ImageNet),
    titik awal insertion adalah gambar yang sangat diburamkan."""
    image_tensor = image_tensor.to(DEVICE)
    order = torch.as_tensor(np.argsort(-saliency.reshape(-1)), device=DEVICE)
    blurred = T.functional.gaussian_blur(image_tensor, kernel_size=51, sigma=20.0)
    deleted, inserted = [], []
    for step in range(DELETION_STEPS + 1):
        count = int(len(order) * step / DELETION_STEPS)
        keep = torch.ones(SIZE * SIZE, device=DEVICE)
        keep[order[:count]] = 0
        keep = keep.view(1, SIZE, SIZE)
        deleted.append(image_tensor * keep)
        inserted.append(image_tensor * (1 - keep) + blurred * keep)
    batch = torch.stack(deleted + inserted)
    scores = scorer(batch, np.full(len(batch), target))
    deletion_curve, insertion_curve = scores[:DELETION_STEPS + 1], scores[DELETION_STEPS + 1:]
    return float(np.trapezoid(deletion_curve, dx=1 / DELETION_STEPS)), float(np.trapezoid(insertion_curve, dx=1 / DELETION_STEPS))


def downsample(saliency):
    resized = Image.fromarray((np.clip(saliency, 0, 1) * 255).astype(np.uint8)).resize((MAP_SIZE, MAP_SIZE), Image.BILINEAR)
    return np.asarray(resized)


# ---------------- deep learning ----------------

def deep_learning_explainers(model):
    from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, ScoreCAM
    wrapped = ClassScoreOutput(model, "class_log_probabilities").eval()  # for probabilities, deletion, insertion
    scores = ClassScoreOutput(model, "class_scores").eval()  # pre-softmax, for the gradient methods
    probabilities = ClassScoreOutput(model, "class_probabilities", bfloat16=True).eval()  # softmax, for Score-CAM
    layer, reshape = cam_target(model)
    # registered before the CAM hooks, so they read float32 activations even when Score-CAM runs in bfloat16
    layer.register_forward_hook(lambda module, inputs, output: output.float())
    layers = [layer]
    score_cam = ScoreCAM(model=probabilities, target_layers=layers, reshape_transform=reshape)
    score_cam.batch_size = 256
    return wrapped, {"grad_cam": GradCAM(model=scores, target_layers=layers, reshape_transform=reshape),
                     "grad_cam_plus_plus": GradCAMPlusPlus(model=scores, target_layers=layers, reshape_transform=reshape),
                     "score_cam": score_cam}


def deep_learning_maps(explainers, image_tensor, target, device):
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    maps = {}
    for method, explainer in explainers.items():
        maps[method] = explainer(input_tensor=image_tensor[None].to(device), targets=[ClassifierOutputTarget(int(target))])[0]
    return maps


# ---------------- machine learning ----------------

def occlusion_map(scorer, image_tensor, target, patch=32, stride=32):
    """Penurunan probabilitas target saat sebuah petak ditutup (nilai 0 = rata-rata ImageNet)."""
    positions = [(top, left) for top in range(0, SIZE - patch + 1, stride) for left in range(0, SIZE - patch + 1, stride)]
    occluded = image_tensor[None].repeat(len(positions), 1, 1, 1)
    for index, (top, left) in enumerate(positions):
        occluded[index, :, top:top + patch, left:left + patch] = 0
    base = scorer(image_tensor[None], np.array([target]))[0]
    drops = base - scorer(occluded, np.full(len(positions), target))
    saliency, counts = np.zeros((SIZE, SIZE)), np.zeros((SIZE, SIZE))
    for drop, (top, left) in zip(drops, positions):
        saliency[top:top + patch, left:left + patch] += drop
        counts[top:top + patch, left:left + patch] += 1
    saliency = np.clip(saliency / np.maximum(counts, 1), 0, None)
    return saliency / saliency.max() if saliency.max() > 0 else saliency


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", choices=("deep_learning", "machine_learning"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only", default="", help="hanya run yang namanya memuat teks ini")
    parser.add_argument("--watch", action="store_true", help="ulangi sampai semua model yang dijelaskan selesai")
    args = parser.parse_args()
    device = DEVICE
    random.seed(args.seed)
    hierarchy = LabelHierarchy()
    class_names = classes()
    to_index = {name: index for index, name in enumerate(class_names)}
    image_root = data_dir()
    test_frame = load_split("test")
    plantdoc_frame, plantdoc_root = plantdoc()
    val_backgrounds = [image_root / p for p in load_split("val").query("label == 'Background_without_leaves'").path]
    plantdoc_classes = sorted(set(plantdoc_frame.label.map(to_index)))

    reference = runlog.RESULTS / SCENARIO / "deep_learning" / f"{REFERENCE_MODEL}-seed{args.seed}" / "probs.npz"
    while not reference.exists():
        if not args.watch:
            sys.exit(f"model acuan belum ada: {reference}")
        time.sleep(60)

    def datasets_from(predictions_file):
        saved = np.load(predictions_file)
        test_labels = saved["y_test"]
        test_predictions = saved["test"].astype(np.float32).argmax(1)
        plantdoc_labels = saved["y_plantdoc"]
        single_view = restrict_to_classes(saved["plantdoc_views"][0].astype(np.float32), plantdoc_classes)
        frame_test, frame_doc = test_frame, plantdoc_frame
        if SMOKE_TEST:  # smoke run hanya menyimpan subset
            frame_test = test_frame.groupby("label").head(3).reset_index(drop=True)
            frame_doc = plantdoc_frame.groupby("label").head(2).reset_index(drop=True)
        return {"plantvillage": (frame_test, test_labels, test_predictions, image_root),
                "plantdoc": (frame_doc, plantdoc_labels, single_view.argmax(1), plantdoc_root)}

    reference_sets = datasets_from(reference)
    frame, labels, predictions, _ = reference_sets["plantdoc"]
    panel = {"plantdoc": choose_samples(frame, labels, predictions, args.seed, "panel", PANEL_SAMPLES_PER_OUTCOME)}

    def ready_runs():
        """Run seed ini yang sudah selesai dilatih, termasuk yang dijelaskan, dan belum punya hasil XAI."""
        folders = sorted((runlog.RESULTS / SCENARIO / args.pipeline).glob(f"*-seed{args.seed}"))
        folders = [f for f in folders if args.only in f.name and is_explained(f.name) and (f / "probs.npz").exists()]
        return [f for f in folders if not (runlog.RESULTS / SCENARIO / "explainability" / f.name / "samples.csv").exists()]

    def finished_count():
        folders = (runlog.RESULTS / SCENARIO / "explainability").glob(f"*-seed{args.seed}")
        pipeline_folders = {f.name for f in (runlog.RESULTS / SCENARIO / args.pipeline).glob(f"*-seed{args.seed}")}
        return sum(1 for f in folders if f.name in pipeline_folders and (f / "samples.csv").exists())

    extractor = None
    while True:
        pending = ready_runs()
        if not pending:
            if not args.watch or args.only or finished_count() >= EXPECTED_MODELS_PER_PIPELINE:
                break
            time.sleep(120)
            continue
        folder = pending[0]
        output = runlog.RESULTS / SCENARIO / "explainability" / folder.name
        config = json.loads((folder / "config.json").read_text())
        started = time.time()
        if args.pipeline == "deep_learning":
            model = LeafDiseaseClassifier(config["timm_weights"], config["structure"], hierarchy, pretrained=False)
            model.load_state_dict(torch.load(CHECKPOINTS / SCENARIO / f"{folder.name}.pt", map_location="cpu"))
            model = model.to(device).eval()
            wrapped, explainers = deep_learning_explainers(model)
            methods = DL_METHODS

            @torch.no_grad()
            def probabilities_of(images):
                outputs = []
                for chunk in images.split(64):
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                        outputs.append(wrapped(chunk.to(device)).float().exp().cpu())
                return torch.cat(outputs).numpy()

            def explain(image_tensor, target):
                return deep_learning_maps(explainers, image_tensor, target, device)

            def explain_one(image_tensor, target, method):
                return deep_learning_maps({method: explainers[method]}, image_tensor, target, device)
        else:
            checkpoint = CHECKPOINTS / SCENARIO / "machine_learning" / f"{folder.name}.joblib"
            if not checkpoint.exists():
                time.sleep(30)  # classifier ditulis sesaat setelah metrics, tunggu sebentar
                continue
            classifier = joblib.load(checkpoint)
            if extractor is None:
                extractor = timm.create_model(config["feature_extractor"], pretrained=True, num_classes=0).to(device).eval()
            methods = ("occlusion",)

            @torch.no_grad()
            def probabilities_of(images):
                features = []
                for chunk in images.split(256):
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                        features.append(extractor(chunk.to(device)).float().cpu())
                return classifier.predict_proba(torch.cat(features).numpy())

            def explain(image_tensor, target):
                return {"occlusion": occlusion_map(scorer, image_tensor, target)}

            def explain_one(image_tensor, target, method):
                return explain(image_tensor, target)

        scorer = Scorer(probabilities_of)
        model_sets = datasets_from(folder / "probs.npz")
        selections = []
        for dataset, (frame, labels, predictions, root) in model_sets.items():
            own = choose_samples(frame, labels, predictions, args.seed, "own")
            parts = [own]
            if dataset in panel:
                shared = panel[dataset].copy()
                shared["outcome_reference"] = shared["outcome"]
                shared["outcome"] = np.where(predictions[shared.row] == labels[shared.row], "correct", "wrong")
                parts.append(shared)
            for part in parts:
                part["dataset"], part["root"] = dataset, str(root)
                part["predicted"] = predictions[part.row]
            selections += parts
        samples = pd.concat(selections, ignore_index=True)

        records, stored_maps = [], {}
        background_rng = np.random.default_rng(args.seed)
        for sample_index, sample in enumerate(samples.itertuples()):
            image = load_rgb(Path(sample.root) / sample.path)
            image_tensor = NORMALIZE(image)
            targets = {"predicted": int(sample.predicted)}
            if sample.outcome == "wrong":
                targets["true"] = int(sample.label)
            mask = None
            if sample.dataset == "plantvillage":
                raw_mask = leaf_mask(np.asarray(image))
                mask = raw_mask > 0 if raw_mask is not None else None
            for target_name, target in targets.items():
                maps = explain(image_tensor, target)
                for method, saliency in maps.items():
                    record = {"sample": sample_index, "target": target_name, "target_class": target, "method": method}
                    if mask is not None:
                        record["leaf_attention"] = attention_inside(saliency, mask)
                        record["leaf_area"] = float(mask.mean())
                    record["deletion_auc"], record["insertion_auc"] = deletion_insertion(scorer, image_tensor, saliency, target)
                    records.append(record)
                    stored_maps[f"{sample_index}/{target_name}/{method}"] = downsample(saliency)
            if sample.dataset == "plantvillage" and mask is not None:
                background = load_rgb(val_backgrounds[background_rng.integers(len(val_backgrounds))])
                composite, composite_mask = composite_on_background(image, background)
                if composite is not None:
                    composite_tensor = NORMALIZE(composite)
                    composite_probabilities = scorer.probabilities_of(composite_tensor[None])[0]
                    composite_target = int(composite_probabilities.argmax())
                    first_method = methods[0]  # Grad-CAM untuk DL, occlusion untuk ML
                    composite_maps = explain_one(composite_tensor, composite_target, first_method)
                    for method, saliency in composite_maps.items():
                        records.append({"sample": sample_index, "target": "composite_predicted",
                                        "target_class": composite_target, "method": method,
                                        "composite_correct": bool(composite_target == sample.label),
                                        "composite_leaf_attention": attention_inside(saliency, composite_mask),
                                        "leaf_area": float(composite_mask.mean())})
                        stored_maps[f"{sample_index}/composite_predicted/{method}"] = downsample(saliency)
            if sample_index % 100 == 0:
                print(f"{folder.name}: {sample_index}/{len(samples)} gambar, {time.time() - started:.0f} s", flush=True)

        output.mkdir(parents=True, exist_ok=True)
        samples.drop(columns=["root"]).to_csv(output / "samples.csv", index_label="sample")
        pd.DataFrame(records).to_csv(output / "scores.csv", index=False)
        np.savez_compressed(output / "maps.npz", **stored_maps)
        (output / "info.json").write_text(json.dumps({"run": folder.name, "methods": list(methods),
                                                      "seconds": time.time() - started, "images": len(samples)}))
        print(folder.name, "selesai dalam", round(time.time() - started), "s", flush=True)
        if args.pipeline == "deep_learning":
            del model, wrapped, explainers
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
