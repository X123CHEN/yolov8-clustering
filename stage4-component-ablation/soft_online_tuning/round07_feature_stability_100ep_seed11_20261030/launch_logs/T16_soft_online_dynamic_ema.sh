#!/bin/bash
set -euo pipefail
cd /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round07_feature_stability_100ep_seed11_20261030/source_snapshot
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
exec /data4/czh/anaconda3/envs/yolo_dg/bin/python -u -m new_experiments.component_ablation.workflow worker --suite /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round07_feature_stability_100ep_seed11_20261030 --experiment T16_soft_online_dynamic_ema >> /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round07_feature_stability_100ep_seed11_20261030/T16_soft_online_dynamic_ema/worker.log 2>&1
