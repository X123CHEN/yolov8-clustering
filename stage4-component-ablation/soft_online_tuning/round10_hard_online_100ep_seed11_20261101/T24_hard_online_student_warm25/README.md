# Hard Online Student首次25轮

对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/unified_soft_online_100ep_seed11_20261022_run1/C_hard_online

改动：相对T15关闭Soft，Hard缓存温度固定且不参与监督；2倍权重，Fixed对照T05

假设：与T05检验Online单组件增量，与配对Soft Online及T02组成共同配方四格消融；Hard标签不受温度及软目标更新率影响。

完整配置与对照协议见experiment_record.json；实际执行配置见run_config.json。
本组沿用批次source_snapshot/train_components.py与launch_logs中的对应脚本。
四处梯度观测位置为每轮第1、266、532、797个batch；这不改变训练样本或损失。

直接Hard Fixed对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round02_strength_100ep_seed11_20261025/T05_hard_fixed_adv2；配对Soft Online：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round07_feature_stability_100ep_seed11_20261030/T15_soft_online_dynamic_warm25；Soft Fixed对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning/round01_100ep_seed11_20261024/T02_soft_fixed_adv2。四格消融判读见../实验计划.md。
