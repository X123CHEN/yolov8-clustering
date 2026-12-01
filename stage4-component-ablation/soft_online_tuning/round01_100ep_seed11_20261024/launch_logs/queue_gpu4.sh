#!/bin/bash
set -euo pipefail
bash /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round01_100ep_seed11_20261024/launch_logs/T01_soft_fixed_tau025.sh
bash /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round01_100ep_seed11_20261024/launch_logs/T03_hard_online_interval10.sh
