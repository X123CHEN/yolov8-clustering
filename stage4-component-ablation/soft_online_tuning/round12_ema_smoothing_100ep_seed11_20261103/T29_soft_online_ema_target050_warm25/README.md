# Soft Online EMA目标更新率0.5首次25轮

原始历史配方对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/D_soft_online

改动：相对T19仅online_feature_model: student -> ema；动态温度、更新率0.5与25/10日程不变

假设：T27更小更新率和T28更早刷新均未超过T19；保留当前最佳幅度与时机，检验EMA特征和温和目标更新的交互。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。

直接单因素对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round09_target_strength_100ep_seed11_20261101/T19_soft_online_dynamic_target050。EMA完整目标替换对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round08_ema_schedule_100ep_seed11_20261031/T17_soft_online_dynamic_ema_warm25。
