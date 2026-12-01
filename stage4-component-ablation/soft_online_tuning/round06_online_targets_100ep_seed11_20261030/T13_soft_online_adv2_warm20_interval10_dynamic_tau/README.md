# Soft Online 日程20/10动态温度

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/D_soft_online

改动：相对T12仅temperature_mode: fixed -> source_margin；每次刷新T=0.5×当前源训练距离差中位数

假设：T12仍低于T02；首次刷新中约79%的软标签L1变化来自未换域图片。检验特征尺度变化后的归属变尖是否限制在线收益。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。

直接对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round05_online_schedule_100ep_seed11_20261029/T12_soft_online_adv2_warm20_interval10

更新机制、具体参数依据、缓存语义及选权判读见../实验计划.md。
