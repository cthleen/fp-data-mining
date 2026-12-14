"""Fine-tuning klasifikasi daun. fit(model_name, cfg) -> (metrics, probs, model).

Baris probs["val"] dan probs["test"] mengikuti CSV. Kolom mengikuti data.classes().
Model yang dikembalikan memakai bobot epoch dengan macro-F1 validasi tertinggi.
"""
import math
import random

import numpy as np
import timm
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

if __package__:
    from . import data, metrics, runlog
else:  # notebook proyek juga mendukung import langsung dari src/
    import data
    import metrics
    import runlog


DEFAULTS = {
    "seed": 2026,
    "epochs": 6,
    "batch_size": 32,
    "lr": 3e-4,
    "weight_decay": 0.05,
    "patience": 3,
    "aug": "standard",
    "loss": "cross_entropy",
    "label_smoothing": 0.1,
    "pretrained": True,
    "amp": True,
    "num_workers": 2,
    "warmup_epochs": 0,
    "ema_decay": None,
}


@torch.inference_mode()
def predict(model, loader, device, amp=False, multi_view=False):
    """Probabilitas (N, C) untuk LeafDataset atau (V, N, C) untuk MultiViewDataset."""
    model.eval()
    batches = []
    for batch in loader:
        images = batch if multi_view else batch[0]
        if multi_view:
            batch_size, views = images.shape[:2]
            images = images.flatten(0, 1)
        with torch.autocast(device.type, enabled=amp):
            logits = model(images.to(device, non_blocking=True))
        probabilities = logits.float().softmax(dim=1)
        if multi_view:
            probabilities = probabilities.reshape(batch_size, views, -1).transpose(0, 1)
        batches.append(probabilities.cpu())
    return torch.cat(batches, dim=1 if multi_view else 0).numpy()


def fit(model_name, cfg, *, train_tf=None):
    """
    Latih model timm memakai split resmi dan early stopping pada val_macro_f1.

    Lihat DEFAULTS untuk konfigurasi. Gunakan train_tf untuk resep train khusus.
    patience=None memakai seluruh anggaran epoch, dengan checkpoint tetap dipilih dari validasi.
    data_root dapat menunjuk folder berisi direktori kelas. device otomatis CUDA/CPU.
    """
    cfg = {**DEFAULTS, **cfg}
    if cfg["epochs"] < 1 or (cfg["patience"] is not None and cfg["patience"] < 1):
        raise ValueError("epochs harus positif dan patience harus positif atau None")
    if not 0 <= cfg["warmup_epochs"] < cfg["epochs"]:
        raise ValueError("warmup_epochs harus lebih kecil dari epochs dan minimal 0")
    if cfg["ema_decay"] is not None and not 0 < cfg["ema_decay"] < 1:
        raise ValueError("ema_decay harus di antara 0 dan 1")
    if cfg["aug"] not in ("standard", "none") or cfg["loss"] != "cross_entropy":
        raise ValueError("Gunakan aug='standard'/'none' dan loss='cross_entropy'")

    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    amp = device.type == "cuda" and cfg["amp"]
    root = cfg.get("data_root") or data.data_dir()
    eval_tf = data.eval_transform()
    if train_tf is None:
        train_tf = data.train_transform() if cfg["aug"] == "standard" else eval_tf

    def loader(split, transform):
        ds = data.LeafDataset(data.load_split(split), transform, root=root)
        return DataLoader(ds, batch_size=cfg["batch_size"], shuffle=(split == "train"),
                          generator=torch.Generator().manual_seed(seed),
                          num_workers=cfg["num_workers"], pin_memory=device.type == "cuda")

    train = loader("train", train_tf)
    val = loader("val", eval_tf)
    model = timm.create_model(model_name, pretrained=cfg["pretrained"],
                              num_classes=len(data.classes())).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    warmup_steps = cfg["warmup_epochs"] * len(train)
    if warmup_steps:
        cosine_steps = cfg["epochs"] * len(train) - warmup_steps

        def lr_factor(step):
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            return 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / cosine_steps))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

    ema = (AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg["ema_decay"]), use_buffers=True)
           if cfg["ema_decay"] is not None else None)
    evaluated = ema.module if ema is not None else model
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    scaler = torch.amp.GradScaler(enabled=amp)

    best_f1 = -1.0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total_loss = 0.0
        samples_seen = 0
        description = f"{model_name} epoch {epoch}/{cfg['epochs']}"
        with tqdm(train, desc=description, unit="batch", leave=False) as progress:
            for images, labels in progress:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=amp):
                    loss = criterion(model(images), labels)
                scaler.scale(loss).backward()
                previous_scale = scaler.get_scale() if warmup_steps or ema is not None else None
                scaler.step(optimizer)
                scaler.update()
                if previous_scale is not None and scaler.get_scale() >= previous_scale:
                    if warmup_steps:
                        scheduler.step()
                    if ema is not None:
                        ema.update_parameters(model)
                samples_seen += len(labels)
                total_loss += loss.item() * len(labels)
                progress.set_postfix_str(f"loss={total_loss / samples_seen:.4f}", refresh=False)
        if not warmup_steps:
            scheduler.step()

        p_val = predict(evaluated, val, device, amp)
        val_metrics = metrics.evaluate(val.dataset.y, p_val, "val")
        f1 = val_metrics["val_macro_f1"]
        train_loss = total_loss / len(train.dataset)
        runlog.log_epoch(epoch=epoch, train_loss=train_loss, val_macro_f1=f1)
        print(f"{model_name} [{epoch}/{cfg['epochs']}] loss={train_loss:.4f} val_macro_f1={f1:.4f}")
        if f1 > best_f1:
            best_epoch, best_f1 = epoch, f1
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in evaluated.state_dict().items()}
            best_val_metrics, best_p_val = val_metrics, p_val
        elif cfg["patience"] is not None and epoch - best_epoch >= cfg["patience"]:
            break

    model.load_state_dict(best_state)
    test = loader("test", eval_tf)
    p_test = predict(model, test, device, amp)
    scores = {**best_val_metrics, **metrics.evaluate(test.dataset.y, p_test, "test"),
              "best_epoch": best_epoch, "epochs_trained": epoch}
    return scores, {"val": best_p_val, "test": p_test}, model
