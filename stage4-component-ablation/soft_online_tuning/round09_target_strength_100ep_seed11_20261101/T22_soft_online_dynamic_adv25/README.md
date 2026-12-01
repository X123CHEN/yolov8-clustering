# Soft Online 动态温度对抗权重2.5倍

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/D_soft_online

改动：相对T15仅adversarial_weight: 基准2倍 -> 2.5倍；同权重Fixed对照T08

假设：T15刷新后对抗/检测梯度比低于T02；检验更强权重能否改善在线目标利用，并用T08隔离Online净收益。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。

直接对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round07_feature_stability_100ep_seed11_20261030/T15_soft_online_dynamic_warm25。同权重Soft Fixed对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round03_local_strength_100ep_seed11_20261027/T08_soft_fixed_adv25。具体机制见../实验计划.md。
