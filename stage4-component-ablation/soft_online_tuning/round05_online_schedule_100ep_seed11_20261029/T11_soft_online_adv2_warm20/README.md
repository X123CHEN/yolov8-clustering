# Soft Online 权重2倍首次更新20轮

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/D_soft_online

改动：相对T10仅首次重聚类: 完成10轮 -> 完成20轮；权重2倍、温度系数0.5、间隔5轮

假设：T10首次更新后软标签变尖，七域较T02低1.263968个百分点；推迟首次更新至源验证损失下降趋缓的20轮，检验早期目标切换的影响。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。

本批直接对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round04_calibration_100ep_seed11_20261028/T10_soft_online_adv2

完整实验依据和Online收益判定见../实验计划.md。
