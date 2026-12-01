#!/bin/bash
set -euo pipefail
cd /data4/czh/yolov8-cluster/yolov8-hard-clustering
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg
exec /data4/czh/anaconda3/envs/yolo_dg/bin/python -u /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage3-soft-online/soft_online_100ep_seed11_20261016_175055/source_snapshot/run_stage3.py new_experiments.stage3_soft_online.worker --suite /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage3-soft-online/soft_online_100ep_seed11_20261016_175055 --experiment C_hard_online >> /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage3-soft-online/soft_online_100ep_seed11_20261016_175055/C_hard_online/worker.log 2>&1
