#!/bin/bash
set -euo pipefail
cd /data4/czh/yolov8-cluster/yolov8-hard-clustering
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=5
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1
exec /data4/czh/anaconda3/envs/yolo_dg/bin/python -u stage4-component-ablation/soft_replay_100ep_seed11_20261019_233639/worker.py >> stage4-component-ablation/soft_replay_100ep_seed11_20261019_233639/worker.log 2>&1
