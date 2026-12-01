# Hard Online 间隔10轮

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/C_hard_online

改动：online_refresh_interval: 5 -> 10

假设：保留第10轮首次刷新，降低目标切换频率，检验源域损失与在线更新频率的关系。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。
