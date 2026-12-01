# Soft Fixed 温度0.25

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/B_soft_fixed

改动：temperature_multiplier: 0.5 -> 0.25

假设：较低温度保留软边界并增强域目标区分度，检验软化程度是否影响检测收益。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。
