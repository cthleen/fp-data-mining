"""Empat struktur klasifikasi S4 di atas backbone yang sama.

| Struktur            | Keluaran                                   | Loss latih                                   | Probabilitas 39 kelas                     |
|---------------------|--------------------------------------------|----------------------------------------------|-------------------------------------------|
| flat                | 39 kelas                                   | CE 39 kelas                                  | softmax                                   |
| hierarchical        | tanaman + kelas di dalam tanaman           | CE tanaman + CE kelas di dalam tanaman benar | p(tanaman) x p(kelas / tanaman)           |
| multi_task          | tanaman + penyakit (nama dipakai lintas tanaman), dua head bebas | CE tanaman + CE penyakit | p(tanaman) x p(penyakit), dinormalkan ke 39 pasangan yang ada |
| conditional         | tanaman + penyakit yang diberi tahu tanamannya | CE tanaman + CE penyakit dengan tanaman benar | p(tanaman) x p(penyakit / tanaman)     |

Semua struktur mengeluarkan log-probabilitas 39 kelas yang urutannya sama dengan data.classes(), jadi bisa dinilai
dengan metrik yang sama, dipakai Grad-CAM, dan digabung di S5.
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

STRUCTURES = ("flat", "hierarchical", "multi_task", "conditional")


def smoothed_negative_log_likelihood(log_probabilities, targets, smoothing, valid_mask=None):
    """Cross-entropy dengan label smoothing yang hanya menyebar ke pilihan yang sah.
    log_probabilities: (B, N) sudah dinormalkan di antara pilihan sah. valid_mask: (B, N) bool, None = semua sah."""
    target_term = -log_probabilities.gather(1, targets[:, None]).squeeze(1)
    if smoothing == 0:
        return target_term.mean()
    if valid_mask is None:
        uniform_term = -log_probabilities.mean(1)
    else:
        safe = log_probabilities.masked_fill(~valid_mask, 0.0)
        uniform_term = -(safe.sum(1) / valid_mask.sum(1))
    return ((1 - smoothing) * target_term + smoothing * uniform_term).mean()


class LeafDiseaseClassifier(nn.Module):
    def __init__(self, backbone_name, structure, hierarchy, pretrained=True, conditional_hidden_size=512):
        super().__init__()
        if structure not in STRUCTURES:
            raise ValueError(f"struktur tidak dikenal: {structure}")
        self.structure = structure
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        # MobileNetV3 adds a 1280 wide conv_head after pooling, so num_features (960) is not the output size
        feature_size = getattr(self.backbone, "head_hidden_size", None) or self.backbone.num_features
        num_classes, num_plants, num_diseases = hierarchy.num_classes, hierarchy.num_plants, hierarchy.num_diseases

        self.register_buffer("plant_of_class", torch.as_tensor(hierarchy.plant_of_class, dtype=torch.long))
        self.register_buffer("disease_of_class", torch.as_tensor(hierarchy.disease_of_class, dtype=torch.long))
        self.register_buffer("plant_membership", torch.as_tensor(hierarchy.plant_membership, dtype=torch.bool))
        self.register_buffer("valid_pair_mask", torch.as_tensor(hierarchy.valid_pair_mask, dtype=torch.bool))

        if structure == "flat":
            self.class_head = nn.Linear(feature_size, num_classes)
        else:
            self.plant_head = nn.Linear(feature_size, num_plants)
        if structure == "hierarchical":
            self.within_plant_head = nn.Linear(feature_size, num_classes)
        if structure == "multi_task":
            self.disease_head = nn.Linear(feature_size, num_diseases)
        if structure == "conditional":
            self.num_plants = num_plants
            self.disease_head = nn.Sequential(nn.Linear(feature_size + num_plants, conditional_hidden_size), nn.ReLU(),
                                              nn.Linear(conditional_hidden_size, num_diseases))

    # ---------- bagian per struktur ----------

    def conditional_disease_log_probabilities(self, features):
        """(B, tanaman, penyakit): log p(penyakit / tanaman, gambar), hanya penyakit yang ada pada tanaman itu."""
        batch_size = features.shape[0]
        plant_codes = torch.eye(self.num_plants, device=features.device, dtype=features.dtype)
        paired = torch.cat([features[:, None, :].expand(-1, self.num_plants, -1),
                            plant_codes[None].expand(batch_size, -1, -1)], dim=2)
        disease_logits = self.disease_head(paired)
        disease_logits = disease_logits.masked_fill(~self.valid_pair_mask[None], float("-inf"))
        return disease_logits.log_softmax(2)

    def forward(self, images):
        """-> dict berisi 'class_log_probabilities' (B, 39) dan keluaran tiap head."""
        features = self.backbone(images)
        outputs = {"features": features}
        if self.structure == "flat":
            outputs["class_log_probabilities"] = self.class_head(features).float().log_softmax(1)
            return outputs

        plant_log_probabilities = self.plant_head(features).float().log_softmax(1)
        outputs["plant_log_probabilities"] = plant_log_probabilities
        plant_part = plant_log_probabilities[:, self.plant_of_class]

        if self.structure == "hierarchical":
            within_logits = self.within_plant_head(features).float()
            membership = self.plant_membership[None]  # (1, tanaman, kelas)
            group_log_normalizer = within_logits[:, None, :].masked_fill(~membership, float("-inf")).logsumexp(2)
            within_log_probabilities = within_logits - group_log_normalizer[:, self.plant_of_class]
            outputs["within_plant_log_probabilities"] = within_log_probabilities
            outputs["class_log_probabilities"] = plant_part + within_log_probabilities
        elif self.structure == "multi_task":
            disease_log_probabilities = self.disease_head(features).float().log_softmax(1)
            outputs["disease_log_probabilities"] = disease_log_probabilities
            joint = plant_part + disease_log_probabilities[:, self.disease_of_class]
            outputs["class_log_probabilities"] = joint.log_softmax(1)  # normalkan ke 39 pasangan yang ada
        else:  # conditional
            conditional = self.conditional_disease_log_probabilities(features.float())
            outputs["conditional_disease_log_probabilities"] = conditional
            outputs["class_log_probabilities"] = plant_part + conditional[:, self.plant_of_class, self.disease_of_class]
        return outputs

    def loss(self, outputs, class_labels, label_smoothing=0.1):
        if self.structure == "flat":
            return smoothed_negative_log_likelihood(outputs["class_log_probabilities"], class_labels, label_smoothing)
        plant_labels = self.plant_of_class[class_labels]
        disease_labels = self.disease_of_class[class_labels]
        plant_loss = smoothed_negative_log_likelihood(outputs["plant_log_probabilities"], plant_labels, label_smoothing)
        if self.structure == "hierarchical":
            valid = self.plant_membership[plant_labels]  # kelas milik tanaman yang benar
            within = outputs["within_plant_log_probabilities"].masked_fill(~valid, 0.0)
            second_loss = smoothed_negative_log_likelihood(within, class_labels, label_smoothing, valid)
        elif self.structure == "multi_task":
            second_loss = smoothed_negative_log_likelihood(outputs["disease_log_probabilities"], disease_labels,
                                                           label_smoothing)
        else:  # conditional: penyakit dinilai dengan tanaman yang benar (teacher forcing)
            given_true_plant = outputs["conditional_disease_log_probabilities"][
                torch.arange(len(class_labels), device=class_labels.device), plant_labels]
            valid = self.valid_pair_mask[plant_labels]
            second_loss = smoothed_negative_log_likelihood(given_true_plant.masked_fill(~valid, 0.0), disease_labels,
                                                           label_smoothing, valid)
        return plant_loss + second_loss


class ClassScoreOutput(nn.Module):
    """Pembungkus untuk Grad-CAM: model(gambar) -> log-probabilitas 39 kelas."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        return self.model(images)["class_log_probabilities"]


def cam_target_layer(model):
    """Lapisan konvolusi terakhir sebelum pooling, untuk Grad-CAM, Grad-CAM++, dan Score-CAM."""
    backbone = model.backbone
    if hasattr(backbone, "stages"):  # ConvNeXt
        return backbone.stages[-1]
    return backbone.blocks[-1]  # EfficientNet dan MobileNetV3 (conv_head MobileNetV3 ada setelah pooling)


if __name__ == "__main__":  # cek mandiri: python src/classification_structures.py
    from label_hierarchy import LabelHierarchy
    hierarchy = LabelHierarchy()
    torch.manual_seed(0)
    images = torch.randn(3, 3, 224, 224)
    labels = torch.tensor([0, 5, 38])
    for structure in STRUCTURES:
        model = LeafDiseaseClassifier("efficientnet_b0", structure, hierarchy, pretrained=False).eval()
        out = model(images)
        total = out["class_log_probabilities"].exp().sum(1)
        assert torch.allclose(total, torch.ones(3), atol=1e-4), (structure, total)
        loss = model.loss(out, labels)
        assert torch.isfinite(loss), structure
        loss.backward()
        print(structure, "OK, loss", round(loss.item(), 3), "sum p", total.tolist())
