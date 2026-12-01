# Soft Online 动态温度目标更新率0.5

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/D_soft_online

改动：相对T15仅online_target_update_rate: 1 -> 0.5；25/10、Student及动态温度不变

假设：T15首次目标L1变化0.120153且仍低于Fixed；保留一半旧目标，检验首次分域扰动与适应速度的折中。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。

直接对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round07_feature_stability_100ep_seed11_20261030/T15_soft_online_dynamic_warm25。同权重Soft Fixed对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round01_100ep_seed11_20261024/T02_soft_fixed_adv2。具体机制见../实验计划.md。
