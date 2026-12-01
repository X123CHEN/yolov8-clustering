# Soft Online 动态温度EMA刷新间隔5轮

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/D_soft_online

改动：相对T16仅刷新间隔: 10 -> 5轮；首次20轮、EMA特征和动态温度保持不变

假设：T16的30/40轮目标变化小于当前Student方案；缩短保持目标不变的间隔，检验EMA滞后之外的标签陈旧，并在25轮选权窗口前产生第二次刷新。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。

直接日程对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round07_feature_stability_100ep_seed11_20261030/T16_soft_online_dynamic_ema；T02为Soft Fixed配方对照，T05为同权重Hard Fixed对照。详细假设见../实验计划.md。
