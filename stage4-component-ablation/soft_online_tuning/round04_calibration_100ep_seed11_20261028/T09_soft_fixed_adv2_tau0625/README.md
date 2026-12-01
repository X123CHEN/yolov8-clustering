# Soft Fixed 权重2倍温度0.625

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/B_soft_fixed

改动：相对T02仅temperature_multiplier: 0.5 -> 0.625；adversarial_weight保持2倍

假设：1、1.5、2、2.5、3倍强度中2倍七域最高；较低温度0.25未改善。保留2倍权重，检验适度平缓的软目标是否改善源域与未见域平衡。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。
