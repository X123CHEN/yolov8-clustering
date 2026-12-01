#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
exec /data4/czh/anaconda3/envs/yolo_dg/bin/python -u /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round11_rate_schedule_100ep_seed11_20261102/launch_logs/notify_milestones.py >> /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round11_rate_schedule_100ep_seed11_20261102/launch_logs/notify_milestones.log 2>&1
