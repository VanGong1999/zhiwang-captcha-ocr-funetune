#!/bin/bash
# Stage 2: final models trained on corrected labels (relabels.json applied automatically by common.load_rows).
set -e
cd "$(dirname "$0")"
mkdir -p logs

run_fold_pair() {
  local f1=$1 f2=$2
  .venv/bin/python -u train.py --name final_r18_80x240 --arch resnet18.a1_in1k --h 80 --w 240 \
    --fold "$f1" --epochs 20 --workers 4 --relabel relabels.json > "logs/final_f${f1}.log" 2>&1 &
  local p1=$!
  .venv/bin/python -u train.py --name final_r18_80x240 --arch resnet18.a1_in1k --h 80 --w 240 \
    --fold "$f2" --epochs 20 --workers 4 --relabel relabels.json > "logs/final_f${f2}.log" 2>&1 &
  local p2=$!
  wait "$p1" "$p2"
}

# 5-fold CV, ResNet18 @ 80x240
run_fold_pair 0 1
run_fold_pair 2 3
.venv/bin/python -u train.py --name final_r18_80x240 --arch resnet18.a1_in1k --h 80 --w 240 \
  --fold 4 --epochs 20 --workers 6 --relabel relabels.json > logs/final_f4.log 2>&1

# Full-data deployment models (train on all 5071, including test; report only via CV)
.venv/bin/python -u train.py --name final_full_r18_80x240 --arch resnet18.a1_in1k --h 80 --w 240 \
  --fold -1 --with-test --seed 1 --epochs 20 --workers 4 --relabel relabels.json > logs/final_full_r18.log 2>&1 &
p3=$!
.venv/bin/python -u train.py --name final_full_r34_64x192 --arch resnet34.a1_in1k --h 64 --w 192 \
  --fold -1 --with-test --seed 2 --epochs 20 --workers 4 --relabel relabels.json > logs/final_full_r34.log 2>&1 &
p4=$!
wait "$p3" "$p4"
echo ALL_FINAL_DONE
for f in logs/final_f*.log logs/final_full_*.log; do echo "== $f"; grep -E "SUMMARY" "$f" || true; done
