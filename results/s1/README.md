# S1: Data preparation & imbalance

Pemilik: Cathleen. Notebook: [`notebooks/s1_data_prep_imbalance.ipynb`](../../notebooks/s1_data_prep_imbalance.ipynb).

Skenario ini bertanya dua hal: apakah cara menyiapkan data dan cara menangani ketimpangan kelas mengubah hasil EfficientNet-B0, dan apa yang membuat model gagal di foto lapangan. Model, jadwal latihan, dan split dikunci. Yang diubah hanya satu hal per run.

## Hasil singkat

1. **Split harus per daun.** Split per gambar menaikkan macro-F1 test 0,8 poin (0,9857 menjadi 0,9938), padahal kenaikan itu semu karena foto dari daun yang sama ada di train dan test.
2. **Ketimpangan kelas bukan masalah di dataset ini.** Bobot kelas, sampler, CMO, logit adjustment, τ-norm, cRT, SMOTE dan variannya, serta weight balancing tidak beda nyata dari baseline. Bobot kelas malah lebih buruk (−0,56 poin).
3. **Masalah sebenarnya adalah latar studio.** Baseline mencapai 98,6% di PlantVillage tetapi sekitar 26% di foto lapangan (PlantDoc).
4. **Obatnya ada di data latih:** ganti latar, augmentasi kuat, Fourier mix (FDA), dan EMA bobot dengan 12 epoch. Akurasi PlantDoc dev naik dari 25,8% menjadi 41,1%. Biayanya macro-F1 PlantVillage turun dari 0,985 menjadi 0,979.
5. **Dengan data PlantVillage saja, B0 hampir mentok** di sekitar 41–43% pada foto lapangan.

## Resep akhir

`bg_paste2_strong_fda_ema_12ep`, dilatih hanya dengan PlantVillage.

| Tahap | Pengaturan |
|---|---|
| Data dan split | PlantVillage Mendeley tanpa augmentasi, 39 kelas. Split per daun (`splits/*.csv`): train 38.787 / val 8.269 / test 8.369 |
| Ganti latar (v2) | Daun dipisah dari latarnya lewat jarak warna Lab terhadap median tepi foto, skala 35–100%, posisi acak, peluang 0,8. Latar baru: separuh dari foto kelas `Background_without_leaves` (hanya split train), separuh dari potongan foto daun lain yang diperbesar dan diburamkan |
| Fourier mix (FDA) | Amplitudo frekuensi rendah (β = 0,05) ditukar dengan foto latar acak, peluang 0,5 |
| Augmentasi kuat | RandomResizedCrop 30–100%, rotasi 30°, ColorJitter 0,4, GaussianBlur p = 0,3 |
| Model dan latihan | EfficientNet-B0 pretrained ImageNet (timm), 224×224. AdamW (lr 3e-4, weight decay 0,05), batch 64, warmup 1 epoch lalu cosine, label smoothing 0,1, mixed precision, **12 epoch** |
| EMA | Rata-rata bobot bergerak (peluruhan 0,999), bobot rata-rata yang dievaluasi dan disimpan |
| Pemilihan | Epoch dengan macro-F1 val terbaik. Test hanya dilaporkan |
| Prediksi di foto lapangan | TTA 8 tampilan (utuh, flip, potongan tengah persegi, tengah 60%, 4 sudut 60%), dan tebakan dibatasi ke kelas daun yang ada di dataset (kelas latar tanpa daun tidak boleh ditebak) |

### Skor (rata-rata 3 seed: 42, 1, 2)

| Data uji | Baseline | Resep akhir |
|---|---|---|
| PlantVillage test, macro-F1 | 0,985 | 0,979 |
| PlantDoc dev, akurasi / macro-F1 | 25,8% / 0,213 | 41,1% / 0,352 |
| PlantDoc test, akurasi / macro-F1 | 31,2% / 0,268 | 43,6% / 0,384 |
| PlantWild (21 kelas), akurasi / macro-F1 | 26,5% / 0,254 | 43,2% / 0,388 |
| Plant Pathology 2020 (apel, 3 kelas), akurasi / macro-F1 | 62,3% / 0,607 | 64,0% / 0,597 |

Catatan pembacaan:
- PlantDoc dev dipakai untuk memilih cara (TTA, pembatasan kelas). PlantDoc test hanya dilaporkan. PlantWild dan Plant Pathology tidak dipakai untuk memilih apa pun, jadi itu uji independen.
- Noise pengukuran (bootstrap foto) ±0,009 di PlantDoc dev dan ±0,028 di PlantDoc test (236 foto saja). Selisih di dalam rentang itu tidak boleh dianggap perbaikan.
- Di Plant Pathology (foto close-up, daun memenuhi bingkai) keunggulan resep akhir **hilang** dengan TTA 8 (macro-F1 0,597 vs 0,607). TTA membantu bila daun kecil di bingkai (PlantDoc, PlantWild) dan merugikan bila daun sudah besar.
- Tidak ada foto PlantDoc, PlantWild, atau Plant Pathology yang dipakai untuk training.

## Semua percobaan

PV = macro-F1 test PlantVillage. Dev = PlantDoc dev (TTA 8, 28 kelas), akurasi / macro-F1. Angka seed 42 kecuali disebut.

| Percobaan | PV | Dev | Lebih baik dari baseline? | Alasan singkat |
|---|---|---|---|---|
| Baseline | 0,985 | 25,8% / 0,213 (3 seed) | | Titik acuan |
| Split per gambar | 0,994 | 24,1% / 0,202 | Skor palsu | Kebocoran daun yang sama. Hanya untuk mengukur kebocoran |
| CLAHE | 0,986 | 19,6% / 0,164 | Tidak | Kontras bukan masalahnya |
| Class weight | 0,980 | 25,7% / 0,209 | Tidak (−0,56 poin, nyata) | Kelas kecil tidak tertinggal |
| Sampler 1/√frekuensi | 0,985 | 24,7% / 0,200 | Tidak | Hanya menggandakan daun yang sama |
| CMO | 0,987 | 29,0% / 0,228 | Tidak nyata | Di bawah semua resep ganti latar |
| SMOTE, cRT, logit adj., τ-norm, weight balancing, dkk. | 0,985–0,988 | tidak berubah | Tidak nyata | Selisih ≤ 0,2 poin, rentang 95% melewati nol |
| Data latih langka (7 kelas dipotong ke ±50 foto) | 0,985 | | Tidak ada perubahan | Kesimpulan imbalance tetap |
| Augmentasi kuat | 0,982 | 29,2% / 0,241 | Ya, sedang | Menambah variasi, latar studio tetap |
| Ganti latar v1 + aug kuat | 0,977 | 35,5% / 0,299 | Ya, besar | Masalah utama adalah latar studio |
| Ganti latar v2 + aug kuat | 0,979 | 39,6% / 0,336 | Ya, besar | Mask lebih bersih, latar lebih beragam |
| Backbone dilatih pelan | 0,937 | 32,9% / 0,286 | Tidak | Merusak adaptasi |
| + Fourier mix (FDA) | 0,974 | 40,0% / 0,340 (3 seed) | Ya, kecil | Mengubah warna dan cahaya, bentuk daun tetap |
| + random erasing | 0,972 | 38,3% / 0,323 | Tidak | Lebih buruk |
| + 12 epoch tanpa EMA | 0,977 | 39,6% / 0,334 | Tidak | Tidak menambah |
| Daun lebih kecil dan banyak daun (B) | 0,971 | 40,1% / 0,348 (3 seed) | Sedikit | Kecil di PlantDoc, lebih jelas di Plant Pathology. Tidak dipakai |
| + EMA, 6 epoch | 0,974 | 39,6% / 0,339 (3 seed) | Setara | EMA tidak terasa di latihan pendek |
| **+ EMA, 12 epoch (resep akhir)** | **0,979** | **41,1% / 0,352 (3 seed)** | Ya, kecil | PV tertinggi di antara resep ganti latar, dev tertinggi |
| TTA 8 tampilan + batas kelas (saat prediksi) | | F1 0,280 → 0,339 (resep FDA, 1 tampilan → TTA) | Ya | Daun di foto lapangan kecil. Tanpa batas kelas, 69% foto baseline ditebak "latar" |
| Sinkhorn (tebakan diseimbangkan tanpa label, opsional) | | F1 0,340 → 0,375 (resep FDA) | Sebagian | Recall naik, presisi turun. Butuh sekumpulan foto tak berlabel |

Probe DINOv3-S beku (200 foto/kelas, classifier linear) + ganti latar mencapai 37,0% / 0,328 di PlantDoc dev, hampir menyamai B0 yang di-fine-tune. Itu arah paling menjanjikan untuk melewati batas B0.

## Kelas yang tetap gagal di foto lapangan

Cedar apple rust (recall 0,11–0,17 di tiga dataset), Tomato Bacterial spot (sekitar 0), Tomato mosaic virus, dan Peach healthy. Ukuran kelas bukan penyebabnya (korelasi jumlah foto latih dengan recall ≈ 0). Penyebabnya komposisi foto berbeda (tanaman utuh, buah, foto stok, daun majemuk) dan label PlantDoc yang berisik.

## Catatan untuk skenario lain

- **S3 (Deep learning):** resep data ini bisa dipasang pada backbone lain, misalnya fine-tune DINOv3. Probe DINOv3-S beku menunjukkan fitur fondasi cukup tahan perubahan domain.
- **S4 (Multi-task learning & XAI):** untuk Grad-CAM, bandingkan peta perhatian baseline dan resep akhir di foto lapangan. Hipotesisnya baseline banyak melihat latar. Belum diuji.
- **S5 (Ensemble & deployment):** di aplikasi, pakai TTA dan batasi tebakan ke kelas daun. Kelas `Background_without_leaves` bisa dipakai sebagai peringatan "tidak terdeteksi daun". Pilihan itu belum diuji di aplikasi.
- **Split dan label** tidak diubah. Semua skor PlantVillage di sini memakai `splits/*.csv` yang sama dengan skenario lain.

## Reproduksi

1. Jalankan notebook di Kaggle (GPU T4). Run yang hasilnya sudah ada dilewati. Latihan resep akhir sekitar 1,5–2 jam GPU per seed. Seed yang sama memberi hasil identik di Kaggle (diuji pada seed 1).
2. Uji eksternal: `scripts/s1_external_eval.py` lalu `scripts/s1_external_score.py` (petunjuk dan syarat data ada di kepala masing-masing skrip). PlantWild v2 berlisensi CC BY-NC-ND 4.0, dan Plant Pathology 2020 harus diunduh dengan menyetujui aturan kompetisinya.
3. Bobot (`.pt`) dan probabilitas per run tidak ada di repo.
