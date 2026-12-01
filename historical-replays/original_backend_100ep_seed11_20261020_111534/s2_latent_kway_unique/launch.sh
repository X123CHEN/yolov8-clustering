#!/bin/bash
set -euo pipefail
cd /data4/czh/yolov8-cluster/yolov8-hard-clustering
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1
unset CUBLAS_WORKSPACE_CONFIG
exec /data4/czh/anaconda3/envs/yolo_dg/bin/python -u /data4/czh/yolov8-cluster/yolov8-hard-clustering/historical-replays/original_backend_100ep_seed11_20261020_111534/run_job.py /data4/czh/yolov8-cluster/yolov8-hard-clustering/historical-replays/original_backend_100ep_seed11_20261020_111534/s2_latent_kway_unique >> /data4/czh/yolov8-cluster/yolov8-hard-clustering/historical-replays/original_backend_100ep_seed11_20261020_111534/s2_latent_kway_unique/worker.log 2>&1
