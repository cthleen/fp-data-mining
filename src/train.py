"""Fine-tuning klasifikasi daun. fit(model_name, cfg) -> (metrics, probs, model).

Baris probs["val"] dan probs["test"] mengikuti CSV. Kolom mengikuti data.classes().
Model yang dikembalikan memakai bobot epoch dengan macro-F1 validasi tertinggi.
"""
import random

import numpy as np
import timm
import torch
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
}


@torch.inference_mode()
def _predict(model, loader, device, amp):
    model.eval()
    batches = []
    for images, _ in loader:
        with torch.autocast(device.type, enabled=amp):
            logits = model(images.to(device, non_blocking=True))
        batches.append(logits.float().softmax(dim=1).cpu())
    return torch.cat(batches).numpy()


def fit(model_name, cfg):
    """
    Latih model timm memakai split resmi dan early stopping pada val_macro_f1.

    Lihat DEFAULTS untuk konfigurasi. aug mendukung 'standard' atau 'none'.
    data_root dapat menunjuk folder berisi direktori kelas. device otomatis CUDA/CPU.
    """
    cfg = {**DEFAULTS, **cfg}
    if cfg["epochs"] < 1 or cfg["patience"] < 1:
        raise ValueError("epochs dan patience harus positif")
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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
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
                scaler.step(optimizer)
                scaler.update()
                samples_seen += len(labels)
                total_loss += loss.item() * len(labels)
                progress.set_postfix_str(f"loss={total_loss / samples_seen:.4f}", refresh=False)
        scheduler.step()

        p_val = _predict(model, val, device, amp)
        val_metrics = metrics.evaluate(val.dataset.y, p_val, "val")
        f1 = val_metrics["val_macro_f1"]
        train_loss = total_loss / len(train.dataset)
        runlog.log_epoch(epoch=epoch, train_loss=train_loss, val_macro_f1=f1)
        print(f"{model_name} [{epoch}/{cfg['epochs']}] loss={train_loss:.4f} val_macro_f1={f1:.4f}")
        if f1 > best_f1:
            best_epoch, best_f1 = epoch, f1
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            best_val_metrics, best_p_val = val_metrics, p_val
        elif epoch - best_epoch >= cfg["patience"]:
            break

    model.load_state_dict(best_state)
    test = loader("test", eval_tf)
    p_test = _predict(model, test, device, amp)
    scores = {**best_val_metrics, **metrics.evaluate(test.dataset.y, p_test, "test"),
              "best_epoch": best_epoch, "epochs_trained": epoch}
    return scores, {"val": best_p_val, "test": p_test}, model
