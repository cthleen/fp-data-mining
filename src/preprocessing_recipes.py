"""Tiga resep preprocessing terbaik S1 (dipilih dari macro-F1 PlantDoc dev) dan satu kontrol, untuk S4.

Kode transformasi disalin dari notebooks/s1_data_prep_imbalance.ipynb tanpa mengubah perilakunya, hanya namanya
dibuat lebih mudah dibaca. Semua transformasi ini hanya dipakai pada data latih.

| Kondisi data                  | Nama run di S1                    | Isi                                                        |
|-------------------------------|-----------------------------------|------------------------------------------------------------|
| no_preprocessing              | baseline                          | augmentasi standar                                         |
| background_fda_ema            | bg_paste2_strong_fda_ema_12ep     | ganti latar v2 + augmentasi kuat + FDA, EMA bobot, 12 epoch |
| multi_leaf_background_fda     | bg_paste2_strong_fda_multi        | ganti latar v3 (daun kecil, 2-4 salinan) + augmentasi kuat + FDA |
| background_fda                | bg_paste2_strong_fda              | ganti latar v2 + augmentasi kuat + FDA                     |
"""
import random

import cv2
import numpy as np
from PIL import Image, ImageFilter
from torchvision import transforms as T

from data import MEAN, SIZE, STD, train_transform

cv2.setNumThreads(1)  # tiap worker data loader cukup satu thread OpenCV, supaya tidak berebut CPU

DATA_CONDITIONS = {
    "no_preprocessing": {"s1_run": "baseline", "epochs": 6, "ema_decay": None,
                         "description": "Standard augmentation only"},
    "background_fda_ema": {"s1_run": "bg_paste2_strong_fda_ema_12ep", "epochs": 12, "ema_decay": 0.999,
                           "description": "Background replacement v2 + strong augmentation + Fourier domain adaptation, "
                                          "EMA weights, 12 epochs"},
    "multi_leaf_background_fda": {"s1_run": "bg_paste2_strong_fda_multi", "epochs": 6, "ema_decay": None,
                                  "description": "Background replacement v3 (smaller leaves, 2-4 copies) + strong "
                                                 "augmentation + Fourier domain adaptation"},
    "background_fda": {"s1_run": "bg_paste2_strong_fda", "epochs": 6, "ema_decay": None,
                       "description": "Background replacement v2 + strong augmentation + Fourier domain adaptation"},
}


def strong_augmentation():
    return T.Compose([T.RandomResizedCrop(SIZE, scale=(0.3, 1.0)),
                      T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(30),
                      T.ColorJitter(0.4, 0.4, 0.4, 0.05),
                      T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
                      T.ToTensor(), T.Normalize(MEAN, STD)])


def leaf_mask(image_array):
    """Masker daun dari jarak warna (a, b di Lab) terhadap warna tepi foto. Kecerahan diabaikan supaya bayangan
    tidak ikut. -> uint8 (0 atau 255), atau None kalau masker tidak meyakinkan."""
    lab = cv2.cvtColor(image_array, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate([lab[:8].reshape(-1, 3), lab[-8:].reshape(-1, 3),
                             lab[:, :8].reshape(-1, 3), lab[:, -8:].reshape(-1, 3)])
    color_distance = np.linalg.norm(lab[..., 1:] - np.median(border[:, 1:], 0), axis=-1)
    color_distance = cv2.GaussianBlur(np.clip(color_distance * 4, 0, 255).astype(np.uint8), (5, 5), 0)
    _, mask = cv2.threshold(color_distance, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    mask = (components == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = cv2.drawContours(np.zeros_like(mask), contours, -1, 255, cv2.FILLED)
    border_coverage = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]]).mean() / 255
    return mask if 0.05 < (mask > 0).mean() < 0.9 and border_coverage < 0.3 else None


class BackgroundReplacement:
    """Ganti latar v2: daun dipotong, diperkecil 35-100%, ditempel di posisi acak pada latar baru. Latar separuh dari
    foto kelas Background_without_leaves (train), separuh dari potongan foto daun lain yang diperbesar dan diburamkan."""

    def __init__(self, background_paths, foliage_paths, probability=0.8):
        self.background_paths, self.foliage_paths, self.probability = background_paths, foliage_paths, probability

    def new_background(self, size):
        if random.random() < 0.5:
            with Image.open(random.choice(self.background_paths)) as background:
                return np.asarray(background.convert("RGB").resize(size))
        with Image.open(random.choice(self.foliage_paths)) as foliage:
            foliage = foliage.convert("RGB")
            crop_fraction = random.uniform(0.3, 0.6)
            left = random.randint(0, int(foliage.width * (1 - crop_fraction)))
            top = random.randint(0, int(foliage.height * (1 - crop_fraction)))
            foliage = foliage.crop((left, top, left + int(foliage.width * crop_fraction),
                                    top + int(foliage.height * crop_fraction))).resize(size)
            return np.asarray(foliage.filter(ImageFilter.GaussianBlur(random.uniform(1, 4))))

    def cut_leaf(self, image_array):
        mask = leaf_mask(image_array)
        if mask is None:
            return None
        rows, cols = np.where(mask > 0)
        box = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
        return image_array[box], mask[box]

    @staticmethod
    def paste(canvas, leaf, mask, scale):
        height, width = canvas.shape[:2]
        new_width, new_height = max(8, int(leaf.shape[1] * scale)), max(8, int(leaf.shape[0] * scale))
        leaf, mask = cv2.resize(leaf, (new_width, new_height)), cv2.resize(mask, (new_width, new_height))
        left, top = random.randint(0, max(0, width - new_width)), random.randint(0, max(0, height - new_height))
        alpha = cv2.GaussianBlur(mask, (7, 7), 0)[..., None] / 255.0
        region = canvas[top:top + new_height, left:left + new_width]
        canvas[top:top + new_height, left:left + new_width] = leaf * alpha + region * (1 - alpha)

    def __call__(self, image):
        if random.random() > self.probability:
            return image
        image_array = np.asarray(image)
        cut = self.cut_leaf(image_array)
        if cut is None:
            return image
        leaf, mask = cut
        height, width = image_array.shape[:2]
        fit_scale = min(width / leaf.shape[1], height / leaf.shape[0])
        canvas = self.new_background((width, height)).astype(np.float32)
        self.paste(canvas, leaf, mask, random.uniform(0.35, 1.0) * fit_scale)
        return Image.fromarray(canvas.astype(np.uint8))


class MultiLeafBackgroundReplacement(BackgroundReplacement):
    """Ganti latar v3: seperti v2, tetapi daun bisa lebih kecil (20-100%) dan separuh waktu ditempel 2-4 salinan,
    meniru daun majemuk atau tanaman utuh. Salinan berasal dari daun yang sama, jadi labelnya tetap benar."""

    def __init__(self, background_paths, foliage_paths, probability=0.8, scale_range=(0.2, 1.0), multi_copy_probability=0.5):
        super().__init__(background_paths, foliage_paths, probability)
        self.scale_range, self.multi_copy_probability = scale_range, multi_copy_probability

    def __call__(self, image):
        if random.random() > self.probability:
            return image
        image_array = np.asarray(image)
        cut = self.cut_leaf(image_array)
        if cut is None:
            return image
        leaf, mask = cut
        height, width = image_array.shape[:2]
        fit_scale = min(width / leaf.shape[1], height / leaf.shape[0])
        canvas = self.new_background((width, height)).astype(np.float32)
        base_scale = random.uniform(*self.scale_range)
        copies = random.randint(2, 4) if random.random() < self.multi_copy_probability else 1
        for copy_index in range(copies):
            scale = base_scale * (1.0 if copy_index == 0 else random.uniform(0.6, 1.0)) * fit_scale
            copy_leaf, copy_mask = leaf, mask
            if random.random() < 0.5:
                copy_leaf, copy_mask = np.ascontiguousarray(leaf[:, ::-1]), np.ascontiguousarray(mask[:, ::-1])
            self.paste(canvas, copy_leaf, copy_mask, scale)
        return Image.fromarray(canvas.astype(np.uint8))


class FourierDomainMix:
    """FDA (Yang dan Soatto, CVPR 2020): amplitudo frekuensi rendah ditukar sebagian dengan foto latar acak, sehingga
    warna dan pencahayaan berubah tetapi bentuk daun dan bercaknya tetap."""

    def __init__(self, background_paths, probability=0.5, beta=0.05):
        self.background_paths, self.probability, self.beta = background_paths, probability, beta

    def __call__(self, image):
        if random.random() > self.probability:
            return image
        source = np.asarray(image).astype(np.float32)
        with Image.open(random.choice(self.background_paths)) as background:
            style = np.asarray(background.convert("RGB").resize(image.size)).astype(np.float32)
        source_spectrum = np.fft.fftshift(np.fft.fft2(source, axes=(0, 1)), axes=(0, 1))
        style_spectrum = np.fft.fftshift(np.fft.fft2(style, axes=(0, 1)), axes=(0, 1))
        amplitude, phase = np.abs(source_spectrum), np.angle(source_spectrum)
        height, width = source.shape[:2]
        radius = int(min(height, width) * self.beta)
        mix_weight = random.uniform(0, 1)
        low = (slice(height // 2 - radius, height // 2 + radius), slice(width // 2 - radius, width // 2 + radius))
        amplitude[low] = mix_weight * np.abs(style_spectrum)[low] + (1 - mix_weight) * amplitude[low]
        mixed = np.fft.ifft2(np.fft.ifftshift(amplitude * np.exp(1j * phase), axes=(0, 1)), axes=(0, 1)).real
        return Image.fromarray(np.clip(mixed, 0, 255).astype(np.uint8))


def build_train_transform(condition, background_paths, foliage_paths):
    """Transformasi data latih untuk satu kondisi data. background_paths dan foliage_paths hanya dari split train."""
    if condition == "no_preprocessing":
        return train_transform()
    if condition in ("background_fda", "background_fda_ema"):
        replacement = BackgroundReplacement(background_paths, foliage_paths)
    elif condition == "multi_leaf_background_fda":
        replacement = MultiLeafBackgroundReplacement(background_paths, foliage_paths)
    else:
        raise ValueError(f"kondisi data tidak dikenal: {condition}")
    return T.Compose([replacement, FourierDomainMix(background_paths), *strong_augmentation().transforms])
