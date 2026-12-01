# Soft Online 对抗权重2倍

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/D_soft_online

改动：相对原D仅adversarial_weight: 基准1倍 -> 2倍；温度0.5、刷新间隔5轮保持原设置

假设：2倍权重下Soft Fixed比同权重Hard Fixed高0.772813个百分点。检验这一强度与原在线更新的交互；与T02比较隔离Online增量。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。
