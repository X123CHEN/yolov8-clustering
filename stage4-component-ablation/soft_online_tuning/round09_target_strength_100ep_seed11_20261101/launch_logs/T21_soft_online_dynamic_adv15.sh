#!/bin/bash
set -euo pipefail
cd /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round09_target_strength_100ep_seed11_20261101/source_snapshot
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
exec /data4/czh/anaconda3/envs/yolo_dg/bin/python -u -m new_experiments.component_ablation.workflow worker --suite /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round09_target_strength_100ep_seed11_20261101 --experiment T21_soft_online_dynamic_adv15 >> /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round09_target_strength_100ep_seed11_20261101/T21_soft_online_dynamic_adv15/worker.log 2>&1
