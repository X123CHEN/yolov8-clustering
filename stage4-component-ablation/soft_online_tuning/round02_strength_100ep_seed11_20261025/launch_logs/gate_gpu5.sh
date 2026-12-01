#!/bin/bash
set -euo pipefail
cd /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round02_strength_100ep_seed11_20261025/source_snapshot
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
exec /data4/czh/anaconda3/envs/yolo_dg/bin/python -u /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round02_strength_100ep_seed11_20261025/launch_logs/wait_for_round01.py T06_soft_fixed_adv3 >> /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round02_strength_100ep_seed11_20261025/T06_soft_fixed_adv3/gate.log 2>&1
