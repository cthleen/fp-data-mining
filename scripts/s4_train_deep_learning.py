"""S4 deep learning: latih empat struktur klasifikasi pada satu backbone dan satu kondisi data.

Keempat struktur (flat, hierarchical, multi_task, conditional) dilatih bersamaan dari batch yang sama: satu data
loader, gambar teraugmentasi yang persis sama, lalu tiap model menjalankan langkahnya sendiri secara bergantian.
Perbandingan antarstruktur jadi berpasangan, dan biaya augmentasi (ganti latar, FDA) hanya dibayar sekali.

Pengaturan latihan sama dengan S1 untuk semua run: AdamW (lr 3e-4, weight decay 0,05), batch 64, warmup 1 epoch
lalu cosine, label smoothing 0,1, mixed precision bf16. Epoch terbaik dipilih dari macro-F1 val PlantVillage.

Pakai (dari akar repo):
    python scripts/s4_train_deep_learning.py --backbone efficientnet_b0 --condition background_fda --seed 42
    FPDM_SMOKE=1 python scripts/s4_train_deep_learning.py ...   # uji cepat: sedikit gambar, 1 epoch
Hasil: results/s4/deep_learning/<run>/{config.json, metrics.json, history.json, predictions.npz}
Bobot: checkpoints/s4/<run>.pt
"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))
import runlog  # noqa: E402
from classification_structures import STRUCTURES, LeafDiseaseClassifier  # noqa: E402
from data import LeafDataset, classes, data_dir, eval_transform, load_split, plantdoc  # noqa: E402
from field_evaluation import MultiViewDataset, plantdoc_parts, plantdoc_scores, plantvillage_scores  # noqa: E402
from label_hierarchy import LabelHierarchy  # noqa: E402
from preprocessing_recipes import DATA_CONDITIONS, build_train_transform  # noqa: E402
from system_info import compute_environment  # noqa: E402

BACKBONES = {  # nama pendek -> bobot timm, sama dengan S3
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "mobilenetv3_large": "mobilenetv3_large_100.ra_in1k",
    "convnext_tiny": "convnext_tiny.fb_in1k",
}
LEARNING_RATE, WEIGHT_DECAY, BATCH_SIZE, LABEL_SMOOTHING = 3e-4, 0.05, 64, 0.1
SMOKE_TEST = os.getenv("FPDM_SMOKE") == "1"
torch.set_num_threads(4)  # server dipakai bersama: batasi thread CPU proses utama
CHECKPOINTS = Path(os.getenv("FPDM_CHECKPOINTS", REPOSITORY / "checkpoints"))


def run_name(backbone, condition, structure, seed):
    return f"{backbone}-{condition}-{structure}-seed{seed}"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model, loader, device, multi_view=False):
    model.eval()
    batches = []
    for batch in loader:
        images = batch[0] if isinstance(batch, (list, tuple)) else batch
        if multi_view:
            batch_size, views = images.shape[:2]
            images = images.flatten(0, 1)
        images = images.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            probabilities = model(images)["class_log_probabilities"].float().exp()
        if multi_view:
            probabilities = probabilities.view(batch_size, views, -1).transpose(0, 1)
        batches.append(probabilities.cpu())
    return torch.cat(batches, dim=1 if multi_view else 0).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument("--condition", choices=DATA_CONDITIONS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--structures", default=",".join(STRUCTURES))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    structures = args.structures.split(",")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    condition = DATA_CONDITIONS[args.condition]
    epochs = 1 if SMOKE_TEST else condition["epochs"]
    scenario_folder = "s4_smoke" if SMOKE_TEST else "s4"
    results_root = runlog.RESULTS / scenario_folder / "deep_learning"

    names = {structure: run_name(args.backbone, args.condition, structure, args.seed) for structure in structures}
    pending = [s for s in structures if not (results_root / names[s] / "metrics.json").exists()]
    if not pending:
        print("semua struktur sudah selesai, dilewati:", list(names.values()))
        return
    structures = pending

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    hierarchy = LabelHierarchy()
    class_names = classes()
    image_root = data_dir()
    train_frame, val_frame, test_frame = (load_split(part) for part in ("train", "val", "test"))
    plantdoc_frame, plantdoc_root = plantdoc()
    if SMOKE_TEST:
        train_frame = train_frame.groupby("label").head(8)
        val_frame, test_frame = (frame.groupby("label").head(3) for frame in (val_frame, test_frame))
        plantdoc_frame = plantdoc_frame.groupby("label").head(2)
    to_index = {name: index for index, name in enumerate(class_names)}
    plantdoc_labels = plantdoc_frame.label.map(to_index).to_numpy()

    background_paths = [image_root / p for p in train_frame[train_frame.label == "Background_without_leaves"].path]
    foliage_paths = [image_root / p for p in train_frame[train_frame.label != "Background_without_leaves"].path]
    train_set = LeafDataset(train_frame, build_train_transform(args.condition, background_paths, foliage_paths), image_root)
    val_set, test_set = (LeafDataset(frame, eval_transform(), image_root) for frame in (val_frame, test_frame))

    set_seed(args.seed)
    loader_options = dict(num_workers=args.workers, pin_memory=device == "cuda", persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_set, BATCH_SIZE, shuffle=True, drop_last=True,
                              generator=torch.Generator().manual_seed(args.seed), prefetch_factor=4, **loader_options)
    val_loader = DataLoader(val_set, 256, **loader_options)
    test_loader = DataLoader(test_set, 256, num_workers=args.workers, pin_memory=device == "cuda")
    plantdoc_loader = DataLoader(MultiViewDataset([plantdoc_root / p for p in plantdoc_frame.path]), 32,
                                 num_workers=args.workers, pin_memory=device == "cuda")

    steps_total, warmup_steps = epochs * len(train_loader), len(train_loader)
    schedule = lambda step: ((step + 1) / warmup_steps if step < warmup_steps
                             else 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / max(1, steps_total - warmup_steps))))
    trainers = {}
    for structure in structures:
        set_seed(args.seed)  # backbone pretrained sama, head diinisialisasi dengan seed yang sama
        model = LeafDiseaseClassifier(BACKBONES[args.backbone], structure, hierarchy).to(device)
        model = model.to(memory_format=torch.channels_last)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        ema_model = (AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(condition["ema_decay"]), use_buffers=True)
                     if condition["ema_decay"] else None)
        trainers[structure] = {"model": model, "optimizer": optimizer, "ema_model": ema_model,
                               "scheduler": torch.optim.lr_scheduler.LambdaLR(optimizer, schedule),
                               "best_f1": -1.0, "best_state": None, "best_epoch": None, "best_val": None,
                               "gpu_seconds": 0.0, "history": []}

    config_common = {"backbone": args.backbone, "timm_weights": BACKBONES[args.backbone], "condition": args.condition,
                     "s1_run": condition["s1_run"], "condition_description": condition["description"],
                     "epochs": epochs, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
                     "weight_decay": WEIGHT_DECAY, "label_smoothing": LABEL_SMOOTHING,
                     "ema_decay": condition["ema_decay"], "warmup_epochs": 1, "precision": "bf16 autocast",
                     "seed": args.seed, "selection": "best epoch by PlantVillage val macro-F1",
                     "trained_jointly_with": structures}
    print(json.dumps({"device": device, "train_images": len(train_set), "steps_per_epoch": len(train_loader),
                      **config_common}, indent=1), flush=True)
    wall_start = time.time()
    for epoch in range(1, epochs + 1):
        epoch_start, data_seconds, running_loss = time.time(), 0.0, {s: 0.0 for s in structures}
        for t in trainers.values():
            t["model"].train()
        batch_start = time.time()
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True)
            data_seconds += time.time() - batch_start
            for structure, t in trainers.items():
                step_start = time.time()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    loss = t["model"].loss(t["model"](images), labels, LABEL_SMOOTHING)
                t["optimizer"].zero_grad(set_to_none=True)
                loss.backward()
                t["optimizer"].step()
                t["scheduler"].step()
                if t["ema_model"] is not None:
                    t["ema_model"].update_parameters(t["model"])
                running_loss[structure] += loss.item()  # item() menunggu GPU selesai, jadi waktu per model akurat
                t["gpu_seconds"] += time.time() - step_start
            batch_start = time.time()

        for structure, t in trainers.items():
            evaluated = t["ema_model"].module if t["ema_model"] is not None else t["model"]
            val_probabilities = predict(evaluated, val_loader, device)
            val_f1 = float(f1_score(val_set.y, val_probabilities.argmax(1), average="macro"))
            t["history"].append({"epoch": epoch, "train_loss": running_loss[structure] / len(train_loader),
                                 "val_macro_f1": val_f1})
            if val_f1 > t["best_f1"]:
                t["best_f1"], t["best_epoch"], t["best_val"] = val_f1, epoch, val_probabilities
                t["best_state"] = {k: v.detach().cpu().clone() for k, v in evaluated.state_dict().items()}
            print(f"[{args.backbone} {args.condition} seed{args.seed}] epoch {epoch}/{epochs} {structure:12s} "
                  f"loss {t['history'][-1]['train_loss']:.4f} val macro-F1 {val_f1:.4f}", flush=True)
        print(f"epoch {epoch} selesai dalam {time.time() - epoch_start:.0f} s (menunggu data {data_seconds:.0f} s)",
              flush=True)

    training_wall_seconds = time.time() - wall_start
    environment = compute_environment()
    for structure, t in trainers.items():
        name = names[structure]
        model = LeafDiseaseClassifier(BACKBONES[args.backbone], structure, hierarchy, pretrained=False)
        model.load_state_dict(t["best_state"])
        model = model.to(device).to(memory_format=torch.channels_last)
        CHECKPOINTS.joinpath(scenario_folder).mkdir(parents=True, exist_ok=True)
        torch.save(t["best_state"], CHECKPOINTS / scenario_folder / f"{name}.pt")

        evaluation_start = time.time()
        test_probabilities = predict(model, test_loader, device)
        plantdoc_view_probabilities = predict(model, plantdoc_loader, device, multi_view=True)
        scores = {**plantvillage_scores(val_set.y, t["best_val"], hierarchy, "val"),
                  **plantvillage_scores(test_set.y, test_probabilities, hierarchy, "test"),
                  **plantdoc_scores(plantdoc_labels, plantdoc_view_probabilities, plantdoc_parts(plantdoc_frame), hierarchy),
                  "best_epoch": t["best_epoch"], "parameters": sum(p.numel() for p in model.parameters()),
                  "train_gpu_seconds": t["gpu_seconds"], "joint_training_wall_seconds": training_wall_seconds,
                  "evaluation_seconds": time.time() - evaluation_start}
        config = {"family": f"deep_learning/{args.backbone}/{structure}", "pipeline": "deep_learning",
                  "structure": structure, **config_common, "compute_environment": environment}
        folder = runlog.save_run(f"{scenario_folder}/deep_learning", name, config, scores, {
            "val": t["best_val"], "test": test_probabilities, "y_val": val_set.y, "y_test": test_set.y,
            "plantdoc_views": plantdoc_view_probabilities, "y_plantdoc": plantdoc_labels})
        (folder / "history.json").write_text(json.dumps(t["history"], indent=1))
        print(name, {k: round(v, 4) for k, v in scores.items() if k.endswith(("macro_f1", "plant_acc"))}, flush=True)


if __name__ == "__main__":
    main()
