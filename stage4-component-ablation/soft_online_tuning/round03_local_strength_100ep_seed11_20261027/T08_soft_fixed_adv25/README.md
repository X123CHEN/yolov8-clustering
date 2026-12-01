# Soft Fixed 对抗权重2.5倍

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/B_soft_fixed

改动：adversarial_weight: 基准权重×2.5，temperature_multiplier保持0.5

假设：2倍七域40.958326%，3倍40.549824%；3倍未见域略升但源域明显下降。检验二者之间的2.5倍，不继续向更强权重外推。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。
