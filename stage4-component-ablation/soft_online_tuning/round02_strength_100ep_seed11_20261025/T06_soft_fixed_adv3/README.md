# Soft Fixed 对抗权重3倍

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/B_soft_fixed

改动：adversarial_weight: 0.014579329162945357 -> 0.043737987488836075（相对T02再乘1.5）

假设：T02同时改善源域与未见域，七域距41%差0.041674个百分点；保持温度0.5，检验相邻的3倍强度，不假设AP随权重单调。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。
