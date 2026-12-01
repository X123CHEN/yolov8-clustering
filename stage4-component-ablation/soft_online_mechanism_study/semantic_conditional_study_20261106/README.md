# 潜在域语义审计与类别条件分析

最新授权：[自动接续执行约定](自动接续执行约定.md)。允许GPU0、1、4、5中的空闲卡；C01完整评估后自动分析并接续有依据的后续验证，每批保留假设、配置、源码、命令、日志、权重与结果。

每次启动前检查进程、用户、显存和利用率。旧T01—T37、M01—M07代码、配置、数据、权重及结果保留，新产物统一在本目录。

当前：离线审计、四模型探针和C01的100轮/标准七域/源探针与两项审计均已完成。C01七域40.382760%，未达到41%；完整结果见[最终报告](final_results.md)，接续依据见[源机制证据](mechanism_evidence.md)。[C02匹配对照](../round07_roi_condition_control_100ep_seed11_20261107/实验计划.md)已在GPU5启动100轮，仅移除类别输入，保持ROI权重与其他协议。

- [研究执行方案](研究执行方案.md)、[实验计划](实验计划.md)、[固定分析配置](study_config.json)
- [44组产物盘点](experiment_inventory.md)、[逐组路径CSV](inventory.csv)
- [潜在域语义审计](latent_domain_semantic_audit.md)、[代表图像](representatives.html)
- [类别条件特征分析](conditional_feature_analysis.md)：四模型源训练特征与固定探针均已完成
- [FAB一致性审计](fab_online_consistency_audit.md)
- [C01刷新后FAB batch记录审计](fab_batch_audit/实验计划.md)：离线比较原分组与假设在线分组的同前向重算挖掘索引，完整训练后自动汇总，不修改FAB
- [证据与唯一候选决策](decision_report.md)：以M04为对照，只增加共享类别条件ROI域对抗
- [类别条件输入配对诊断](condition_usage_audit/实验计划.md)：已通过短快照实现检查；正式诊断等待C01完整训练后读取所选Student及对应判别器，检查类别输入对输出/梯度的作用

类别探针未观察到M04相对T02整体下降，但同类别域偏移方向具有类别依赖，支持一次条件对抗检验。原FAB保持不变。候选实现、检查、源训练梯度标定及后续完整训练位于model_validation/；新增固定权重为0.22017749279966878，由96张源训练图像的训练态初始化梯度量级匹配确定，不使用AP。

源训练图像12742张，共27475个有效GT ROI，1个面积非正标注框排除。冻结各自best检测EMA；源图像按7644/2549/2549固定为探针train/validation/test，所有模型使用相同image ID划分。

特征数据保存在features/，统计、探针模型/预测、bootstrap区间保存在results/，运行日志在logs/。旧训练入口未修改。
