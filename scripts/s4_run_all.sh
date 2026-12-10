#!/bin/bash
# Jalankan seluruh eksperimen S4 secara berurutan. Run yang sudah selesai dilewati, jadi aman dijalankan ulang.
# Pakai (dari akar repo, venv aktif):  bash scripts/s4_run_all.sh 42 1 2
# Urutan per seed: deep learning (3 backbone x 4 kondisi data, 4 struktur dilatih bersamaan),
# machine learning (4 kondisi data x 3 classifier x 4 struktur), lalu XAI untuk seed 42.
set -u
SEEDS=${@:-42 1 2}
BACKBONES="efficientnet_b0 mobilenetv3_large convnext_tiny"
CONDITIONS="no_preprocessing background_fda_ema multi_leaf_background_fda background_fda"
mkdir -p logs

for seed in $SEEDS; do
  for backbone in $BACKBONES; do
    for condition in $CONDITIONS; do
      log=logs/deep_learning-$backbone-$condition-seed$seed.log
      echo "$(date '+%F %T') mulai DL $backbone $condition seed$seed"
      python scripts/s4_train_deep_learning.py --backbone "$backbone" --condition "$condition" --seed "$seed" >> "$log" 2>&1 \
        || echo "$(date '+%F %T') GAGAL DL $backbone $condition seed$seed (lihat $log)"
    done
  done
  for condition in $CONDITIONS; do
    log=logs/machine_learning-$condition-seed$seed.log
    echo "$(date '+%F %T') mulai ML $condition seed$seed"
    python scripts/s4_train_machine_learning.py --condition "$condition" --seed "$seed" >> "$log" 2>&1 \
      || echo "$(date '+%F %T') GAGAL ML $condition seed$seed (lihat $log)"
  done
  if [ "$seed" = "42" ]; then
    for pipeline in deep_learning machine_learning; do
      echo "$(date '+%F %T') mulai XAI $pipeline seed$seed"
      python scripts/s4_explain.py --pipeline "$pipeline" --seed "$seed" >> "logs/explain-$pipeline-seed$seed.log" 2>&1 \
        || echo "$(date '+%F %T') GAGAL XAI $pipeline seed$seed"
    done
  fi
done
echo "$(date '+%F %T') SEMUA SELESAI"
