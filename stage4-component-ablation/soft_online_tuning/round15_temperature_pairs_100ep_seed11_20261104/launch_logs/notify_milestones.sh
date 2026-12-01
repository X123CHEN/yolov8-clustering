#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
exec /data4/czh/anaconda3/envs/yolo_dg/bin/python -u /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round15_temperature_pairs_100ep_seed11_20261104/launch_logs/notify_milestones.py >> /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round15_temperature_pairs_100ep_seed11_20261104/launch_logs/notify_milestones.log 2>&1
