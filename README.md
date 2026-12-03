# Identification of Plant Leaf Diseases (FP Data Mining)

Klasifikasi 39 kelas daun (PlantVillage versi Mendeley, 55.448 citra) dengan protokol bebas kebocoran: split per daun, augmentasi dan resampling hanya di data latih.

## Struktur

```
splits/        train.csv val.csv test.csv        (path,label,group; masuk git)
src/           data.py train.py features.py metrics.py runlog.py
notebooks/     00_eda_split, s1..s5 (satu notebook per skenario), 99_merge_results
results/       s1..s5/<run>/ (config.json, metrics.json)  ->  leaderboard.csv, best.json, best/*.npz
app/           streamlit_app.py
scripts/       download_data.py
```

## Pemilik

| Skenario | Notebook | Pemilik |
|---|---|---|
| EDA + split | `00_eda_split` | Cathleen |
| S1 Data preparation & imbalance | `s1_data_prep_imbalance` | Cathleen |
| S2 Feature engineering & ML | `s2_features_ml` | Fabian |
| S3 Deep learning (+ `src/train.py`) | `s3_deep_learning` | Ryan |
| S4 Multi-task learning & XAI | `s4_multitask_xai` | Steven |
| S5 Ensemble & deployment (+ `app/`) | `s5_ensemble_deploy` | Hans |

## Alur kerja

1. `python scripts/download_data.py`, lalu jalankan `00_eda_split` untuk membuat `splits/*.csv` (blocker, selesaikan paling awal).
2. S2 mengekstrak fitur lebih awal (dipakai SMOTE di S1 dan ensemble di S5). S3 dan S4 menghasilkan probabilitas.
3. Tiap variasi eksperimen = satu `save_run(...)` = satu folder di `results/<skenario>/<run>/`.
4. Di akhir: `99_merge_results` membuat `leaderboard.csv` (semua run) dan `best.json` (terbaik per skenario dan metode, dipilih dari **val**).
5. S5 dan Streamlit membaca `results/best.json`; tidak ada pelatihan ulang.

## Hasil yang di-commit

- Semua run: `config.json` + `metrics.json` (kecil).
- Probabilitas: hanya yang terbaik (`results/best/`). Checkpoint: **tidak** di git; taruh di GitHub Release / Hugging Face / Kaggle Dataset dan isi `checkpoint_url` di cfg.

## Kaggle

Cell pertama tiap notebook meng-clone repo ini. Simpan `WANDB_API_KEY` di Add-ons, Secrets (opsional). Unduh folder `results/` dari output Kaggle lalu commit lewat branch dan PR.

Cek cepat kode pencatat hasil: `python src/runlog.py`
