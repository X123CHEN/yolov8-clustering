#!/bin/bash
set -euo pipefail
cd /data4/czh/yolov8-cluster/yolov8-hard-clustering
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8
exec /data4/czh/anaconda3/envs/yolo_dg/bin/python -u /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage3-soft-online/originalD_dualEMA_100ep_seed11_20261017_165229/source_snapshot/run_original_d.py new_experiments.stage3_original_d_ema.workflow worker --suite /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage3-soft-online/originalD_dualEMA_100ep_seed11_20261017_165229 --experiment F_original_D_center_teacher_EMA >> /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage3-soft-online/originalD_dualEMA_100ep_seed11_20261017_165229/F_original_D_center_teacher_EMA/worker.log 2>&1
