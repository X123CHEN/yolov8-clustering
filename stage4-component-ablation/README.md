# 统一协议组件对照

统一训练入口为项目根目录`train_components.py`，组件开关与实验队列集中在`component_config.py`。
使用方法见[统一入口说明](../new_experiments/component_ablation/README.md)。主指标为未见四域VOC均值，同时报告七域、源三域、逐域及COCO。

当前Soft/Online批次：[unified_soft_online_100ep_seed11_20261022_run1](unified_soft_online_100ep_seed11_20261022_run1/README.md)。
GPU4按B Soft Fixed→A Hard Fixed排队，GPU5按C Hard Online→D Soft Online排队；各组训练与标准评估完成后启动下一组。
四组均从基座初始化，seed11、100轮；Soft和Online只改变对抗域目标，FAB使用固定硬标签。

已完成硬域基线：[unified_hard_100ep_seed11_20261021_121703](unified_hard_100ep_seed11_20261021_121703/README.md)。
包括纯检测、国家域多专家、潜在域多专家、潜在域Hard K-way；旧配置保留为hard实验组。

原始S4记录：

历史套件：[controlled_100ep_seed11_20261018_171850](controlled_100ep_seed11_20261018_171850/README.md)。

GPU 0、1、4、5分别运行纯检测、潜在域多专家、潜在域Hard K-way和潜在域Soft Fixed K-way。四组均采用Unique、seed11、100轮及统一确定性后端，训练完成后自动执行标准七域测试。

本批采用统一训练器和冻结源码，保留历史方法的检测、FAB、对抗损失及优化协议。历史结果在套件的 `historical/` 单独汇总；同批结果及差分见 `四组实验对比报告.md`。
