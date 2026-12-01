# Soft Online Student更新率0.5对抗权重1.5倍

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/D_soft_online

改动：相对T19仅对抗权重2倍→1.5倍；更新率0.5、特征来源及刷新日程不变，Fixed对照T07

假设：检验温和软目标更新与对抗强度的交互；已有1.5倍Online实验采用完整目标替换，不能代替此配对。不预设当前对抗过强。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。

本批直接对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round09_target_strength_100ep_seed11_20261101/T19_soft_online_dynamic_target050。仅改变对抗权重；同权重Fixed对照T07。
