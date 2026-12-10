#!/bin/bash
# Jalankan S4 untuk satu seed dengan tiga antrean paralel, supaya muat dalam anggaran waktu:
#   antrean A (CPU berat): EfficientNet-B0 dan MobileNetV3, lalu machine learning
#   antrean B (GPU berat): ConvNeXt-Tiny
#   antrean C: XAI deep learning dan machine learning, mengerjakan model segera setelah model itu selesai dilatih
# Run yang sudah selesai dilewati. Pakai (dari akar repo, venv aktif):  bash scripts/s4_run_parallel.sh 42 [pid_yang_ditunggu]
set -u
seed=${1:-42}
wait_for_pid=${2:-}
CONDITIONS="no_preprocessing background_fda_ema multi_leaf_background_fda background_fda"
mkdir -p logs

stamp() { echo "$(date '+%F %T') $*"; }

deep_learning() {  # backbone kondisi jumlah_worker
  local log=logs/deep_learning-$1-$2-seed$seed.log
  stamp "mulai DL $1 $2 seed$seed"
  python scripts/s4_train_deep_learning.py --backbone "$1" --condition "$2" --seed "$seed" --workers "$3" >> "$log" 2>&1 \
    || stamp "GAGAL DL $1 $2 seed$seed (lihat $log)"
}

queue_a() {
  if [ -n "$wait_for_pid" ]; then
    stamp "antrean A menunggu proses $wait_for_pid selesai"
    while kill -0 "$wait_for_pid" 2>/dev/null; do sleep 20; done
  fi
  for backbone in efficientnet_b0 mobilenetv3_large; do
    for condition in $CONDITIONS; do deep_learning "$backbone" "$condition" 12; done
  done
  for condition in $CONDITIONS; do
    stamp "mulai ML $condition seed$seed"
    python scripts/s4_train_machine_learning.py --condition "$condition" --seed "$seed" --jobs 12 \
      >> "logs/machine_learning-$condition-seed$seed.log" 2>&1 || stamp "GAGAL ML $condition seed$seed"
  done
  stamp "antrean A selesai"
}

queue_b() {
  for condition in $CONDITIONS; do deep_learning convnext_tiny "$condition" 8; done
  stamp "antrean B selesai"
}

queue_c() {
  stamp "mulai XAI deep learning seed$seed"
  python scripts/s4_explain.py --pipeline deep_learning --seed "$seed" --watch >> "logs/explain-deep_learning-seed$seed.log" 2>&1 \
    || stamp "GAGAL XAI deep learning"
  stamp "mulai XAI machine learning seed$seed"
  python scripts/s4_explain.py --pipeline machine_learning --seed "$seed" --watch >> "logs/explain-machine_learning-seed$seed.log" 2>&1 \
    || stamp "GAGAL XAI machine learning"
  stamp "antrean C selesai"
}

queue_a > logs/queue_a-seed$seed.log 2>&1 &
queue_b > logs/queue_b-seed$seed.log 2>&1 &
if [ "$seed" = "42" ]; then
  queue_c > logs/queue_c-seed$seed.log 2>&1 &
fi
wait
stamp "SEED $seed SELESAI"
