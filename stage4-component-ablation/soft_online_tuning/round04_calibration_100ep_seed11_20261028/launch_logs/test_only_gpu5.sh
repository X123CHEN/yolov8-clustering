#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
exec /data4/czh/anaconda3/envs/yolo_dg/bin/python -u /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round04_calibration_100ep_seed11_20261028/launch_logs/test_only.py T10_soft_online_adv2 5 >> /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round04_calibration_100ep_seed11_20261028/T10_soft_online_adv2/test_only_worker.log 2>&1
