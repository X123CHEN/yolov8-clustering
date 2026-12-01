# Hard Fixed 对抗权重2倍对照

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/A_hard_fixed

改动：adversarial_weight: 0.014579329162945357 -> 0.029158658325890714

假设：T02七域40.958326%，较原Soft Fixed提高1.054073个百分点；补同权重Hard Fixed，分离共同权重调整与软标签的贡献。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。
