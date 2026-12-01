#!/bin/bash
set -euo pipefail
cd /data4/czh/yolov8-cluster/yolov8-hard-clustering
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=5
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8
exec /data4/czh/anaconda3/envs/yolo_dg/bin/python -u /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/controlled_100ep_seed11_20261018_171850/source_snapshot/run_components.py new_experiments.component_ablation.workflow worker --suite /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/controlled_100ep_seed11_20261018_171850 --experiment 03_latent_kway_soft_fixed >> /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/controlled_100ep_seed11_20261018_171850/03_latent_kway_soft_fixed/worker.log 2>&1
