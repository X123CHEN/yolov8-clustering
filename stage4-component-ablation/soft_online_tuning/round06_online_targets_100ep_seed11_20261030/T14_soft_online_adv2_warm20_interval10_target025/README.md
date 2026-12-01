# Soft Online 日程20/10软目标更新率0.25

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/D_soft_online

改动：相对T12仅online_target_update_rate: 1 -> 0.25；q更新为0.75×旧目标+0.25×当前距离软归属

假设：T12首次软目标L1跳变0.209277；更新率0.25将单次跳变约束为原来的四分之一，接近后续普通刷新幅度，检验逐步更新目标的效果。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。

直接对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round05_online_schedule_100ep_seed11_20261029/T12_soft_online_adv2_warm20_interval10

更新机制、具体参数依据、缓存语义及选权判读见../实验计划.md。
