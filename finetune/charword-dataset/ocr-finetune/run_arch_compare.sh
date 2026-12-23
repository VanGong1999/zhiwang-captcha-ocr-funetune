#!/bin/bash
set -e
cd "$(dirname "$0")"
mkdir -p logs
.venv/bin/python -u train.py --name r18_80x240 --arch resnet18.a1_in1k --fold 0 --epochs 40 2>&1 | grep -v Warning > logs/r18_f0.log
.venv/bin/python -u train.py --name r34_64x192 --arch resnet34.a1_in1k --h 64 --w 192 --fold 0 --epochs 40 2>&1 | grep -v Warning > logs/r34_f0.log
