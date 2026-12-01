# Soft Online 权重2倍首次更新20轮间隔10轮

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/D_soft_online

改动：相对T11仅刷新间隔: 5 -> 10轮；首次更新20轮、权重2倍、温度系数0.5

假设：与T11配对检验延后首次更新后减少目标切换频率的作用；既有T03是Hard且权重1倍，不能替代当前Soft权重2倍的对照。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。

本批直接对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round05_online_schedule_100ep_seed11_20261029/T11_soft_online_adv2_warm20

完整实验依据和Online收益判定见../实验计划.md。
