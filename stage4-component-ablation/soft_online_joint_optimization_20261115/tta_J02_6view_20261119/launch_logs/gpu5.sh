#!/bin/bash
set -euo pipefail
cd /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_joint_optimization_20261115/tta_J02_6view_20261119/source_snapshot
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-be27f98f-bb91-b712-0823-5e26c700058b
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec /data4/czh/anaconda3/envs/yolo_dg/bin/python -u -m new_experiments.component_ablation.evaluate --weights /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_joint_optimization_20261115/round01_soft_centers_100ep_seed11_20261115/J02_student_r050_soft_centers/best_epoch_weights.pth --output /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_joint_optimization_20261115/tta_J02_6view_20261119/shards/gpu5 --experiment J02_student_r050_soft_centers --seed 11 --domains new_China_MotorBike Japan United_States
