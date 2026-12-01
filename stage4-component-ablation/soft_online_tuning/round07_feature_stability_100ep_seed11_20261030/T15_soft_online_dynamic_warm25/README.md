# Soft Online 动态温度首次更新25轮

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/D_soft_online

改动：相对T13仅首次重聚类: 完成20轮 -> 完成25轮；动态温度、间隔10轮、完整软目标替换

假设：T13选权28轮、T02选权29轮且源域仍有差距；推迟5轮，检验在选权窗口前减少固定初始分域的扰动，同时保留实际在线更新。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。

直接对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round06_online_targets_100ep_seed11_20261030/T13_soft_online_adv2_warm20_interval10_dynamic_tau

更新日程、特征提取模型与选权判读见../实验计划.md。
