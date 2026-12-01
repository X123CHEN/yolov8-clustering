# Soft Online EMA目标更新率0.5首次20轮

原始历史配方对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/D_soft_online

改动：相对T28仅online_feature_model: student -> ema；动态温度、更新率0.5与20/10日程不变

假设：EMA效果依赖首次刷新时机；与T28隔离特征来源，与T16隔离更新率，与T29检验EMA及平滑下20/25轮时机。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。

直接单因素对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round11_rate_schedule_100ep_seed11_20261102/T28_soft_online_dynamic_target050_warm20。EMA完整目标替换对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round07_feature_stability_100ep_seed11_20261030/T16_soft_online_dynamic_ema。
