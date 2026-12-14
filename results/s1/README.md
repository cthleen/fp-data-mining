# S1: Data preparation & imbalance

Pemilik: Cathleen. Notebook: [`notebooks/s1_data_prep_imbalance.ipynb`](../../notebooks/s1_data_prep_imbalance.ipynb).

Di `main` hanya ada run model akhir (`bg_paste2_strong_fda_ema_12ep_seed1`, family `s1_final_b0`), supaya `merge()` dan S5 hanya mengambil satu model dari S1. Semua 55 run percobaan (`config.json` dan `metrics.json`) yang menjadi sumber tabel di bawah ada di branch [`s1-cathleen`](https://github.com/cthleen/fp-data-mining/tree/s1-cathleen/results/s1).

Skenario ini bertanya dua hal: apakah cara menyiapkan data dan cara menangani class imbalance mengubah hasil EfficientNet-B0, dan apa yang membuat model gagal di foto lapangan. Model, jadwal training, dan split dikunci. Yang diubah hanya satu hal per run.

## Hasil singkat

1. **Split harus per daun.** Split per gambar menaikkan macro-F1 test 0,8 poin (0,9857 menjadi 0,9938), padahal kenaikan itu semu karena foto dari daun yang sama ada di train dan test.
2. **Class imbalance bukan masalah di dataset ini.** Class weight, sampler, CMO, logit adjustment, τ-norm, cRT, SMOTE dan variannya, serta weight balancing tidak beda nyata dari baseline. Class weight malah lebih buruk (−0,56 poin).
3. **Masalah sebenarnya adalah background studio.** Baseline mencapai 98,6% di PlantVillage tetapi sekitar 26% di foto lapangan (PlantDoc).
4. **Obatnya ada di training data:** background replacement, strong augmentation, Fourier mix (FDA), dan EMA dengan 12 epoch. Akurasi PlantDoc dev naik dari 25,8% menjadi 41,1%. Biayanya macro-F1 PlantVillage turun dari 0,985 menjadi 0,979.
5. **Dengan data PlantVillage saja, B0 hampir mentok** di sekitar 41–43% pada foto lapangan.

## Resep akhir

`bg_paste2_strong_fda_ema_12ep`, di-train hanya dengan PlantVillage.

| Tahap | Pengaturan |
|---|---|
| Data dan split | PlantVillage Mendeley tanpa augmentasi, 39 kelas. Split per daun (`splits/*.csv`): train 38.787 / val 8.269 / test 8.369 |
| Background replacement (v2) | Daun dipisah dari background-nya lewat jarak warna Lab terhadap median tepi foto, scale 35–100%, posisi acak, probability 0,8. Background baru: separuh dari foto kelas `Background_without_leaves` (hanya split train), separuh dari crop foto daun lain yang di-zoom dan di-blur |
| Fourier mix (FDA) | Amplitude frekuensi rendah (β = 0,05) ditukar dengan foto background acak, probability 0,5 |
| Strong augmentation | RandomResizedCrop 30–100%, rotation 30°, ColorJitter 0,4, GaussianBlur p = 0,3 |
| Model dan training | EfficientNet-B0 pretrained ImageNet (timm), 224×224. AdamW (lr 3e-4, weight decay 0,05), batch 64, warmup 1 epoch lalu cosine, label smoothing 0,1, mixed precision, **12 epoch** |
| EMA | Exponential moving average dari weights (decay 0,999). Weights hasil EMA yang dievaluasi dan disimpan |
| Model selection | Epoch dengan macro-F1 val terbaik. Test hanya dilaporkan |
| Inference di foto lapangan | TTA 8 views (utuh, flip, center crop persegi, center 60%, 4 corner crop 60%), dan prediksi dibatasi ke kelas daun yang ada di dataset (kelas background tanpa daun tidak boleh ditebak) |

### Skor (rata-rata 3 seed: 42, 1, 2)

| Data uji | Baseline | Resep akhir |
|---|---|---|
| PlantVillage test, macro-F1 | 0,985 | 0,979 |
| PlantDoc dev, akurasi / macro-F1 | 25,8% / 0,213 | 41,1% / 0,352 |
| PlantDoc test, akurasi / macro-F1 | 31,2% / 0,268 | 43,6% / 0,384 |
| PlantWild (21 kelas), akurasi / macro-F1 | 26,5% / 0,254 | 43,2% / 0,388 |
| Plant Pathology 2020 (apel, 3 kelas), akurasi / macro-F1 | 62,3% / 0,607 | 64,0% / 0,597 |

Catatan pembacaan:
- PlantDoc dev dipakai untuk memilih cara (TTA, class restriction). PlantDoc test hanya dilaporkan. PlantWild dan Plant Pathology tidak dipakai untuk memilih apa pun, jadi itu uji independen.
- Noise pengukuran (bootstrap per foto) ±0,009 di PlantDoc dev dan ±0,028 di PlantDoc test (236 foto saja). Selisih di dalam rentang itu tidak boleh dianggap perbaikan.
- Di Plant Pathology (foto close-up, daun memenuhi frame) keunggulan resep akhir **hilang** dengan TTA 8 views (macro-F1 0,597 vs 0,607). TTA membantu bila daun kecil di frame (PlantDoc, PlantWild) dan merugikan bila daun sudah besar.
- Tidak ada foto PlantDoc, PlantWild, atau Plant Pathology yang dipakai untuk training.

### Uji signifikansi (bootstrap per daun)

Selisih antar metode di PlantVillage test sering hanya 0,1–0,2 poin, kira-kira 8–16 foto, jadi perlu diuji apakah selisih itu nyata. Test di-resample 1.000 kali (with replacement) **per daun**, bukan per foto, karena foto dari daun yang sama saling berkaitan. Di tiap sampel dihitung selisih macro-F1 terhadap baseline. Bila confidence interval 95% (persentil 2,5 dan 97,5) melewati nol, selisihnya belum bisa disebut nyata. Hasilnya: semua metode imbalance memberi selisih positif ≤ +0,2 poin dengan interval yang melewati nol, kecuali class weight yang nyata lebih buruk (−0,56 poin).

### Calibration (ECE)

ECE (15 bin, dari `metrics.json`, rata-rata 3 seed) di PlantVillage test hampir sama untuk kedua model, jadi resep akhir tidak mengubah calibration:

| Model | ECE val | ECE test | Rata-rata confidence / akurasi (test, seed 42) |
|---|---|---|---|
| Baseline | 0,107 | 0,103 | 0,886 / 0,986 |
| Resep akhir | 0,112 | 0,102 | 0,877 / 0,980 |

Modelnya **underconfident** (confidence lebih rendah daripada akurasi), bukan overconfident. Dugaan penyebabnya label smoothing 0,1, yang membatasi confidence sekitar 0,9. Dugaan itu belum diuji. Arah calibration di foto lapangan juga belum dicek. S5 memakai temperature scaling, jadi angka ini perlu dibaca bersama hasil calibration mereka.

## Kelas kecil (small classes)

7 kelas terkecil di training set (108–320 foto) tidak lebih sulit di PlantVillage. Resep akhir, rata-rata 3 seed (dihitung dari `probs.npz`):

| Kelas | Foto train | Foto test | Recall | F1 |
|---|---|---|---|---|
| Potato healthy | 108 | 24 | 0,917 | 0,956 |
| Apple Cedar apple rust | 191 | 40 | 0,992 | 0,992 |
| Peach healthy | 252 | 57 | 1,000 | 0,997 |
| Raspberry healthy | 254 | 52 | 1,000 | 1,000 |
| Tomato mosaic virus | 261 | 57 | 1,000 | 0,997 |
| Grape healthy | 297 | 63 | 1,000 | 0,997 |
| Strawberry healthy | 320 | 68 | 1,000 | 1,000 |

Rata-rata F1 7 kelas ini 0,991 (recall 0,987), di atas macro-F1 keseluruhan 0,979. Yang paling turun hanya Potato healthy, dan itu 2 dari 24 foto test. Kegagalan di foto lapangan juga tidak terkait ukuran kelas: di `per_class.csv`, Raspberry healthy (254 foto train) recall PlantDoc-nya 0,83, sedangkan Peach healthy (252 foto) hampir 0 dan Tomato mosaic virus (261 foto) 0,045. Ini bukti langsung bahwa class imbalance bukan masalah di dataset ini.

## Semua percobaan

PV = macro-F1 test PlantVillage. Dev = PlantDoc dev (TTA 8, 28 kelas), akurasi / macro-F1. Angka seed 42 kecuali disebut.

| Percobaan | PV | Dev | Lebih baik dari baseline? | Alasan singkat |
|---|---|---|---|---|
| Baseline | 0,985 | 25,8% / 0,213 (3 seed) | | Titik acuan |
| Split per gambar (random split) | 0,994 | 24,1% / 0,202 | Skor palsu | Leakage dari daun yang sama. Hanya untuk mengukur leakage |
| CLAHE | 0,986 | 19,6% / 0,164 | Tidak | Contrast bukan masalahnya |
| Class weight | 0,980 | 25,7% / 0,209 | Tidak (−0,56 poin, nyata) | Kelas kecil tidak tertinggal |
| Sampler 1/√frequency | 0,985 | 24,7% / 0,200 | Tidak | Hanya menggandakan daun yang sama |
| CMO | 0,987 | 29,0% / 0,228 | Tidak nyata | Di bawah semua resep background replacement |
| SMOTE, cRT, logit adj., τ-norm, weight balancing, dkk. | 0,985–0,988 | tidak berubah | Tidak nyata | Selisih ≤ 0,2 poin, interval 95% melewati nol |
| Scarce training data (7 kelas dipotong ke ±50 foto) | 0,985 | | Tidak ada perubahan | Kesimpulan imbalance tidak berubah |
| Strong augmentation | 0,982 | 29,2% / 0,241 | Ya, sedang | Menambah variasi, background studio tetap |
| Background replacement v1 + strong aug | 0,977 | 35,5% / 0,299 | Ya, besar | Masalah utama adalah background studio. Mask v1: threshold Otsu pada saturation HSV (background abu-abu hampir tidak berwarna), tetapi ikut memotong bayangan daun |
| Background replacement v2 + strong aug | 0,979 | 39,6% / 0,336 | Ya, besar | Mask lebih bersih (jarak warna Lab, bayangan tidak ikut), background lebih beragam |
| Backbone dengan lr kecil (slow backbone) | 0,937 | 32,9% / 0,286 | Tidak | Menghambat adaptasi |
| + Fourier mix (FDA) | 0,974 | 40,0% / 0,340 (3 seed) | Ya, kecil | Mengubah warna dan lighting, bentuk daun tetap |
| + random erasing | 0,972 | 38,3% / 0,323 | Tidak | Lebih buruk |
| + 12 epoch tanpa EMA | 0,977 | 39,6% / 0,334 | Tidak | Tidak menambah |
| Daun lebih kecil dan banyak daun (multi-leaf, B) | 0,971 | 40,1% / 0,348 (3 seed) | Sedikit | Kecil di PlantDoc, lebih jelas di Plant Pathology. Tidak dipakai |
| + EMA, 6 epoch | 0,974 | 39,6% / 0,339 (3 seed) | Setara | EMA tidak terasa di training pendek |
| **+ EMA, 12 epoch (resep akhir)** | **0,979** | **41,1% / 0,352 (3 seed)** | Ya, kecil | PV tertinggi di antara resep ganti latar, dev tertinggi |
| TTA 8 views + class restriction (saat inference) | | F1 0,280 → 0,339 (resep FDA, 1 view → TTA) | Ya | Daun di foto lapangan kecil. Tanpa class restriction, 69% foto baseline diprediksi "background" |
| Sinkhorn (prediksi diseimbangkan tanpa label, opsional) | | F1 0,340 → 0,375 (resep FDA) | Sebagian | Recall naik, precision turun. Butuh sekumpulan foto tanpa label |

Frozen DINOv3-S probe (200 foto/kelas, linear classifier) + background replacement mencapai 37,0% / 0,328 di PlantDoc dev, hampir menyamai B0 yang di-fine-tune. Itu arah paling menjanjikan untuk melewati batas B0.

## Kelas yang tetap gagal di foto lapangan

Cedar apple rust (recall 0,11–0,17 di tiga dataset), Tomato Bacterial spot (sekitar 0), Tomato mosaic virus, dan Peach healthy. Ukuran kelas bukan penyebabnya (korelasi jumlah foto train dengan recall ≈ 0). Penyebabnya komposisi foto berbeda (tanaman utuh, buah, foto stok, daun majemuk) dan label PlantDoc yang noisy.

## Catatan untuk skenario lain

- **S3 (Deep learning):** resep data ini bisa dipasang pada backbone lain, misalnya fine-tune DINOv3. Frozen DINOv3-S probe menunjukkan foundation model features cukup tahan terhadap domain shift.
- **S4 (Multi-task learning & XAI):** untuk Grad-CAM, bandingkan attention map baseline dan resep akhir di foto lapangan. Hipotesisnya baseline banyak melihat background. Belum diuji.
- **S5 (Ensemble & deployment):** di aplikasi, pakai TTA dan class restriction ke kelas daun. Kelas `Background_without_leaves` bisa dipakai sebagai peringatan "tidak terdeteksi daun". Pilihan itu belum diuji di aplikasi.
- **Split dan label** tidak diubah. Semua skor PlantVillage di sini memakai `splits/*.csv` yang sama dengan skenario lain.

## Gambar

Semua ada di [`figures/`](figures/).

**Background replacement dan Fourier mix.** Baris atas foto asli (background studio), tengah background replacement v2, bawah background replacement + FDA. Contoh dari training set, hanya dipakai saat training.

![Contoh ganti latar](figures/contoh_ganti_latar.png)

**Domain shift.** Baris PlantVillage (training set) dibanding PlantDoc, PlantWild, dan Plant Pathology 2020, untuk kelas yang sama.

![Contoh dataset eksternal](figures/contoh_dataset_eksternal.png)

**Confusion matrix.**

| Data | Baseline | Resep akhir |
|---|---|---|
| PlantDoc dev | ![](figures/cm_plantdoc_dev_baseline.png) | ![](figures/cm_plantdoc_dev_terbaik.png) |
| PlantDoc test | ![](figures/cm_plantdoc_test_baseline.png) | ![](figures/cm_plantdoc_test_terbaik.png) |

PlantVillage test (resep akhir): diagonal hampir penuh, kesalahan terbanyak Tomato Yellow Leaf Curl ke Bacterial spot.

![PlantVillage test](figures/cm_plantvillage_test.png)

## Reproduksi

1. Jalankan notebook di Kaggle (GPU T4). Run yang hasilnya sudah ada dilewati. Training resep akhir sekitar 1,5–2 jam GPU per seed. Seed yang sama memberi hasil identik di Kaggle (diuji pada seed 1).
2. Uji eksternal: `scripts/s1_external_eval.py` lalu `scripts/s1_external_score.py` (petunjuk dan syarat data ada di kepala masing-masing skrip). PlantWild v2 berlisensi CC BY-NC-ND 4.0, dan Plant Pathology 2020 harus diunduh dengan menyetujui aturan kompetisinya.
3. Weights (`.pt`) dan probabilitas per run tidak ada di repo.
