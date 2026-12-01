# Soft/Online 调参：round05_online_schedule_100ep_seed11_20261029

目标为七域等权VOC AP50至少41%，以原始数值all7_voc_map50>=0.41判断。
固定seed11、100轮、batch12、workers8、Unique、初始化、FAB分组、SGD/Adam、确定性后端与标准七域测试。
以最低源验证检测loss选检测EMA。训练与聚类仅使用源训练数据，验证与测试不拟合聚类。

GPU2：Soft Online 权重2倍首次更新20轮
GPU3：Soft Online 权重2倍首次更新20轮间隔10轮
每个任务完成训练及七域测试后，队列才运行下一组。失败停止该卡队列，检查进程与状态后处理。
统一入口为source_snapshot/train_components.py；源码与配置在prepare时冻结，后续根目录改动不影响本批。
本批固定对抗权重0.029158658325890714与温度系数0.5，仅调整首次在线重聚类轮次和刷新间隔；训练与聚类算法沿用第一批源码，具体因果对照见experiment_record.json。

各实验experiment_record.json记录假设、相对对照的改动、完整配置、启动脚本与历史评估协议。
run_config.json记录实际训练参数；training_state.pt保存模型、EMA、优化器、随机状态与域缓存。
保留训练/测试日志、逐轮指标、域缓存、best/last权重及完整测试结果。
environment.txt与clustering_environment.txt分别记录训练和K-means环境；源码快照记录实际算法。
source_snapshot仍使用项目内既有数据与初始化权重，数据、S0缓存和基础权重需一并保留。

comparison.csv与调参对比报告.md每30秒随worker刷新，汇总到上级experiments.csv及实验总览.md。
历史对照直接复用；最终采用的新共同参数配方补匹配Hard对照，数值达标与Soft独立收益分开判断。
各批verification.json记录对应检查范围；仅标量调参时验证配置差异、训练源码与已验证快照的一致性。
本批是seed11探索性调参，七域测试被重复用于搜索反馈，不能据此宣称独立测试或跨seed稳定收益。

依据：历史Soft Fixed的第11至25轮首batch对抗/检测梯度比中位数约0.0859%，Hard Fixed约0.560%。
历史Soft Online刷新后平均最大归属概率由初始0.836升至约0.911至0.919；Hard Online源域下降但未见域略升。
这些是待检验机制的线索，不等于已证明的AP下降原因。
对抗训练依据：https://jmlr.org/papers/volume17/15-239/15-239.pdf
温度与软分配依据：https://people.inf.ethz.ch/arbenz/Rose98-IEEE-Proc.pdf

本批详细假设、T11/T12直接对照、来源与选权判读见[实验计划](实验计划.md)。GPU2/3设备映射见hardware.json；仅更新既有日程参数。
