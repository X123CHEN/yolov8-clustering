# Soft Online 动态温度

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/D_soft_online

改动：temperature_mode: fixed -> source_margin

假设：每次刷新后固定距离差中位数与温度的比例为2，检验特征尺度变化引起的软目标变尖是否影响收益。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。
