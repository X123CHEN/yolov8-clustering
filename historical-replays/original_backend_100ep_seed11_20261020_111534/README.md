# 原入口与历史后端重跑

三个实验分别从原基础权重重新训练100轮，保留各自训练实现和历史production后端，不使用S4训练入口或其全局确定性设置。

| 实验 | 原始训练入口 | GPU | 状态 |
|---|---|---:|---|
| S1 latent_unique | 存档train_style_adv.py → utils.comparison_training | 5 | [状态](s1_latent_unique/status.json) |
| S2 04_latent_kway_unique | 存档new_experiments.kway_domain.training | 3 | [状态](s2_latent_kway_unique/status.json) |
| S3 B_soft_fixed | 存档new_experiments.stage3_soft_online.training | 1 | [状态](s3_soft_fixed/status.json) |

三组均使用原启动记录指定的`/data4/czh/anaconda3/envs/yolo_dg/bin/python`，seed11、batch12、workers8、Unique、100轮。线程变量和GPU顺序沿用原启动脚本。保留原worker播种实现、损失、优化器、训练验证和选权规则。原入口调用seed_everything后重新开启cuDNN benchmark；进程内记录并核实benchmark=True、cuDNN deterministic=True、全局确定性算法=False；不设置CUBLAS_WORKSPACE_CONFIG。

每组训练完成后自动测试best检测EMA。S1使用当时标准复测的get_map_new.py和标准解码器快照；S2/S3使用各自存档标准测试模块。七域9433张，confidence=0.001、NMS IoU=0.5，无letterbox、无TTA。S1早期旧解码器结果不作为主对照。

每组`status.json`每30秒更新训练阶段、完成轮数及最早逐轮指标差异；日志保存在该组实验目录内。完成后自动生成`重跑对比报告.md`、`replay_comparison.json`以及批次`历史重跑对比报告.md`。报告对比逐轮指标、现存检查点、最终训练状态及标准测试结果，时间与显存不作为数值相等条件。

## 恢复范围

S2/S3训练源码从各自完整快照复制；S1的8个存档训练文件全部保留，缺失共享依赖从S2快照补齐。`source_origins.json`逐文件记录来源。S1未存档依赖无法证明与当时逐字节一致；S1/S3没有完整历史软件版本记录，采用原命令指定的现存环境。S2有版本记录，可核对当前版本。

原训练源码保持不变。`run_archived.py`只将已经改名的latent_domain_analysis数据路径映射到stage0-latent_domain_analysis，并在保存运行配置时读取实际后端及依赖位置；配置比较只规范化这项路径变更。

S1标准复测也独立保留了评估快照，解码器记录指向实际使用文件。三组均不自动断点续训；若中断，先确认状态后再决定恢复方式。

历史production后端不保证逐位重复。这次重跑检验历史结果能否再现，不预设必须恢复原AP，也不把单次差异直接归因为某个组件。
