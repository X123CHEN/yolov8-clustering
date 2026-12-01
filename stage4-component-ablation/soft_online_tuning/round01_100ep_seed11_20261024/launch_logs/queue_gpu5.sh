#!/bin/bash
set -euo pipefail
bash /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round01_100ep_seed11_20261024/launch_logs/T02_soft_fixed_adv2.sh
bash /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round01_100ep_seed11_20261024/launch_logs/T04_soft_online_dynamic_tau.sh
