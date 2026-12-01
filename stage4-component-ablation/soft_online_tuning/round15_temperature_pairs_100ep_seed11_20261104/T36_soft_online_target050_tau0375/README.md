# Soft Online 更新率0.5温度0.375

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/D_soft_online

改动：相对T19仅温度系数0.5→0.375；初始与在线刷新共同使用此系数，其他训练参数不变

假设：温度改变当前距离目标的软硬程度，更新率混合新旧目标，两者不等价。补齐Fixed/Online同温度配对，检验0.5在Online下是否仍合适。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。

本批直接对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round09_target_strength_100ep_seed11_20261101/T19_soft_online_dynamic_target050。仅温度系数改变，初始目标同步改变。同温度Fixed：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round15_temperature_pairs_100ep_seed11_20261104/T35_soft_fixed_adv2_tau0375。
