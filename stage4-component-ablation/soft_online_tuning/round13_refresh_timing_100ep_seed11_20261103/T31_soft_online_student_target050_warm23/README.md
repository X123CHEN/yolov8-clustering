# Soft Online Student更新率0.5首次23轮

原始历史配方对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/D_soft_online

改动：相对T19仅online_warmup_epochs: 25 -> 23；Student、动态温度、更新率0.5及间隔10轮不变

假设：Student更新率0.5时25轮优于20轮；在已有20/25轮之间检验23轮，判断中间时点能否兼顾稳定分域与更新适应时间。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。

直接单因素对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round09_target_strength_100ep_seed11_20261101/T19_soft_online_dynamic_target050。共同Soft Fixed对照：T02。
