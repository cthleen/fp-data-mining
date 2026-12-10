"""S4 XAI per head: Grad-CAM terpisah untuk head tanaman dan head penyakit pada struktur selain flat.

Struktur hierarchical, multi_task, dan conditional punya dua keluaran. Script ini menjawab apakah kedua head melihat
bagian gambar yang berbeda, misalnya head penyakit ke bercak dan head tanaman ke bentuk daun.

| Struktur     | Head tanaman                 | Head kedua                                                 |
|--------------|------------------------------|------------------------------------------------------------|
| hierarchical | p(tanaman)                   | p(kelas / tanaman), target = kelas yang ditebak            |
| multi_task   | p(tanaman)                   | p(penyakit), target = penyakit yang ditebak                |
| conditional  | p(tanaman)                   | p(penyakit / tanaman tebakan), target = penyakit yang ditebak |

Gambar yang dipakai sama dengan scripts/s4_explain.py untuk model itu (results/s4/explainability/<run>/samples.csv),
jadi peta per head bisa disandingkan dengan peta gabungan 39 kelas.

Ukuran:
- leaf_attention: bagian energi peta di dalam masker daun (PlantVillage).
- head_map_correlation: korelasi Pearson antara peta head tanaman dan peta head kedua.
- head_top20_overlap: irisan dibagi gabungan (IoU) 20% piksel terpenting kedua peta.

Pakai (dari akar repo):  python scripts/s4_explain_heads.py --seed 42 [--watch]
Hasil: results/s4/explainability_heads/<run>/{scores.csv, maps.npz}
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))
sys.path.insert(0, str(REPOSITORY / "scripts"))
import runlog  # noqa: E402
from classification_structures import LeafDiseaseClassifier, cam_target  # noqa: E402
from data import data_dir, plantdoc  # noqa: E402
from label_hierarchy import LabelHierarchy  # noqa: E402
from preprocessing_recipes import leaf_mask  # noqa: E402
from s4_explain import NORMALIZE, SCENARIO, CHECKPOINTS, attention_inside, downsample, is_explained, load_rgb  # noqa: E402

torch.set_num_threads(4)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HEAD_STRUCTURES = ("hierarchical", "multi_task", "conditional")
EXPECTED_MODELS = 18  # 3 backbone x 3 struktur x 2 kondisi data


class HeadOutput(nn.Module):
    """model(gambar) -> skor satu head sebelum softmax (Grad-CAM memakai skor sebelum softmax).
    Untuk conditional, tanaman kondisi diisi lewat given_plant."""

    def __init__(self, model, head):
        super().__init__()
        self.model, self.head, self.given_plant = model, head, None

    def forward(self, images):
        outputs = self.model(images)
        if self.head == "plant":
            return outputs["plant_logits"]
        structure = self.model.structure
        if structure == "hierarchical":
            return outputs["within_plant_logits"]
        if structure == "multi_task":
            return outputs["disease_logits"]
        conditional = outputs["conditional_disease_logits"]  # (B, tanaman, penyakit)
        return conditional[torch.arange(len(images), device=images.device), self.given_plant]


def top_fraction_overlap(first, second, fraction=0.2):
    count = int(first.size * fraction)
    top_first = set(np.argsort(-first.reshape(-1))[:count].tolist())
    top_second = set(np.argsort(-second.reshape(-1))[:count].tolist())
    return len(top_first & top_second) / len(top_first | top_second)


def main():
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    hierarchy = LabelHierarchy()
    roots = {"plantvillage": data_dir(), "plantdoc": plantdoc()[1]}
    explanations = runlog.RESULTS / SCENARIO / "explainability"
    output_root = runlog.RESULTS / SCENARIO / "explainability_heads"

    def pending_runs():
        candidates = sorted((runlog.RESULTS / SCENARIO / "deep_learning").glob(f"*-seed{args.seed}"))
        return [f for f in candidates
                if any(f"-{s}-" in f.name for s in HEAD_STRUCTURES) and is_explained(f.name)
                and (explanations / f.name / "samples.csv").exists()
                and not (output_root / f.name / "scores.csv").exists()]

    while True:
        pending = pending_runs()
        if not pending:
            done = len(list(output_root.glob(f"*-seed{args.seed}/scores.csv"))) if output_root.exists() else 0
            if not args.watch or done >= EXPECTED_MODELS:
                break
            time.sleep(120)
            continue
        folder = pending[0]
        started = time.time()
        config = json.loads((folder / "config.json").read_text())
        model = LeafDiseaseClassifier(config["timm_weights"], config["structure"], hierarchy, pretrained=False)
        model.load_state_dict(torch.load(CHECKPOINTS / SCENARIO / f"{folder.name}.pt", map_location="cpu"))
        model = model.to(DEVICE).eval()
        heads = {"plant": HeadOutput(model, "plant").eval(), "second": HeadOutput(model, "second").eval()}
        layer, reshape = cam_target(model)
        cams = {name: GradCAM(model=head, target_layers=[layer], reshape_transform=reshape) for name, head in heads.items()}

        samples = pd.read_csv(explanations / folder.name / "samples.csv")
        records, stored_maps = [], {}
        for sample in samples.itertuples():
            image = load_rgb(roots[sample.dataset] / sample.path)
            image_tensor = NORMALIZE(image)[None].to(DEVICE)
            predicted_class = int(sample.predicted)
            predicted_plant = int(hierarchy.plant_of_class[predicted_class])
            second_target = predicted_class if model.structure == "hierarchical" else int(hierarchy.disease_of_class[predicted_class])
            heads["second"].given_plant = torch.tensor([predicted_plant], device=DEVICE)
            plant_map = cams["plant"](input_tensor=image_tensor, targets=[ClassifierOutputTarget(predicted_plant)])[0]
            second_map = cams["second"](input_tensor=image_tensor, targets=[ClassifierOutputTarget(second_target)])[0]
            record = {"sample": sample.sample, "dataset": sample.dataset, "selection": sample.selection,
                      "outcome": sample.outcome, "label": sample.label, "predicted": predicted_class,
                      "plant_correct": bool(hierarchy.plant_of_class[sample.label] == predicted_plant),
                      "head_map_correlation": float(np.corrcoef(plant_map.reshape(-1), second_map.reshape(-1))[0, 1]),
                      "head_top20_overlap": top_fraction_overlap(plant_map, second_map)}
            if sample.dataset == "plantvillage":
                mask = leaf_mask(np.asarray(image))
                if mask is not None:
                    record["plant_head_leaf_attention"] = attention_inside(plant_map, mask > 0)
                    record["second_head_leaf_attention"] = attention_inside(second_map, mask > 0)
            records.append(record)
            stored_maps[f"{sample.sample}/plant_head"] = downsample(plant_map)
            stored_maps[f"{sample.sample}/second_head"] = downsample(second_map)

        output = output_root / folder.name
        output.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(output / "scores.csv", index=False)
        np.savez_compressed(output / "maps.npz", **stored_maps)
        print(folder.name, len(records), "gambar,", round(time.time() - started), "s", flush=True)
        del model, heads, cams
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
