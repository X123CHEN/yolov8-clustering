#!/bin/bash
set -euo pipefail
cd /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_joint_optimization_20261115/round03_adversarial_strength_100ep_seed11_20261117/source_snapshot
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-fc3f624b-2372-0a08-ab7a-1a3e80dfc70d
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1
exec /data4/czh/anaconda3/envs/yolo_dg/bin/python -u -m new_experiments.component_ablation.workflow worker --suite /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_joint_optimization_20261115/round03_adversarial_strength_100ep_seed11_20261117 --experiment J10_student_r050_adv25
