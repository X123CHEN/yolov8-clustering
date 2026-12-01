# YOLOv8 潜在域聚类与跨域检测实验档案

**最新快照：S0—S5，实验完成截至2026-11-20，归档日期2026-11-30。**

- [完整附件与全部模型权重](https://github.com/X123CHEN/yolov8-clustering/releases/tag/snapshot-20261130-complete)
- [实验、权重及测试结果索引](publication/README.md)
- [下载与原始路径说明](publication/DOWNLOAD.md)
- [上次快照与当前进度对照](docs/项目快照与当前实验进度对照_20261130.md)
- [2026-10-16历史快照](SNAPSHOT_20261016.md)

|阶段|内容与结果入口|
|---|---|
|S0|[潜在域发现与K=2](stage0-latent_domain_analysis/README.md)|
|S1/S2|[国家域、潜在域、多专家和K-way对照](docs/methods/04_实验结果与论文表述.md)|
|S3|[Soft/Online四组对照](stage3-soft-online/soft_online_100ep_seed11_20261016_175055/四组实验对比报告.md)|
|S4 T系列|[37组Soft/Online调参](stage4-component-ablation/soft_online_tuning/实验总览.md)|
|S4 M/C系列|[温度、中心、类别条件及背景机制研究](stage4-component-ablation/soft_online_mechanism_study/实验简明汇总_供后续方案分析_20261111.md)|
|S4 成熟阶段/LODO|[有效暴露、成熟选权及源国留一验证](stage4-component-ablation/online_exposure_validation_20261111/最终简明汇总_供后续分析_20261115.md)|
|S4 J系列|[20组软中心联合优化](stage4-component-ablation/soft_online_joint_optimization_20261115/实验总览.md)|
|S5|[FAB→SupCon消融](stage5-supcon-ablation/实验总览.md)|

代表结果为J02标准单视图七域VOC AP50 41.018999%，同权重六视图TTA为42.002341%；S01 SupCon为40.287114%。各模式的源验证选权、测试口径与限制见原报告。

本次发布保存原实验代码、配置、日志、结果及权重；发布过程中没有运行训练、推理或评估。模型和数据附件需另行下载，现有绝对路径需要按下载机器适配。

[原YOLOv8工程说明](README_original.md) · [许可证](LICENSE) · [数据来源](publication/DATA_ATTRIBUTION.md)
