# Soft Fixed 对抗权重1.5倍

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/B_soft_fixed

改动：adversarial_weight: 基准权重×1.5，temperature_multiplier保持0.5

假设：同权重2倍时Soft比Hard高0.772813个百分点；3倍较2倍七域下降0.408503个百分点。向2倍以下检验1.5倍，寻找更合适的源域与未见域平衡。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。
