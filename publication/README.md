# 实验档案索引

本快照保存截至2026-11-20完成、于2026-11-30整理的S0—S5实验及历史重跑。训练、推理和评估均未在发布过程中重新运行。

|文件|用途|
|---|---|
|[experiment_weights.csv](experiment_weights.csv)|所有已保存best与实验目录、配置、选权记录的对应关系；短跑检查单独标记|
|[test_results_index.csv](test_results_index.csv)|已有summary.csv的位置及七域、源三域、未见四域VOC AP50；汇总直接来自已有CSV|
|[weight_files.csv](weight_files.csv)|best、末轮、成熟窗口和诊断所需权重/状态清单|
|[file_inventory.csv](file_inventory.csv)|当前项目收录文件、大小及Git/Release存放位置|
|[excluded_checkpoints.csv](excluded_checkpoints.csv)|未收录的中间权重和未被记录引用的训练恢复状态；服务器原文件保持保留|
|[DATA_ATTRIBUTION.md](DATA_ATTRIBUTION.md)|数据来源与许可|
|[DOWNLOAD.md](DOWNLOAD.md)|Release附件下载、解压及历史路径说明|

索引是归档目录，不是新实验结果。测试模式以各目录原evaluation_config和报告为准，单视图、TTA、LODO、成熟窗口结果分别保留。

早期K=3风格实验所需的三个专家best另外保存在legacy-style-experts附件中，来源见[external_dependencies.csv](external_dependencies.csv)。S1/S2正式五专家及初始化仍保留在历史快照目录。

[Release附件清单](release_assets.csv)列出每个包的下载地址；权重索引同时标明该文件所在压缩包。
