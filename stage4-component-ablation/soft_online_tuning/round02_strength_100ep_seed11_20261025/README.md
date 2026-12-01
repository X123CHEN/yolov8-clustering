# Soft/Online 调参：round02_strength_100ep_seed11_20261025

本批已完成100轮与七域评估，结果及匹配对照见[第二批结论](第二批结论.md)。

训练诊断：[前50轮对照](diagnostics/epoch050_comparison.md)。

目标为七域等权VOC AP50至少41%，以原始数值all7_voc_map50>=0.41判断。
固定seed11、100轮、batch12、workers8、Unique、初始化、FAB分组、SGD/Adam、确定性后端与标准七域测试。
以最低源验证检测loss选检测EMA。训练与聚类仅使用源训练数据，验证与测试不拟合聚类。

GPU4：Hard Fixed 对抗权重2倍对照
GPU5：Soft Fixed 对抗权重3倍
每个任务完成训练及七域测试后，队列才运行下一组。失败停止该卡队列，检查进程与状态后处理。
统一入口为source_snapshot/train_components.py；源码与配置在prepare时冻结，后续根目录改动不影响本批。
本批只调整对抗权重。T05为T02的匹配Hard对照；T06保持软温度系数0.5，将T02权重再乘1.5。训练算法与第一批源码相同。

各实验experiment_record.json记录假设、相对对照的改动、完整配置、启动脚本与历史评估协议。
run_config.json记录实际训练参数；training_state.pt保存模型、EMA、优化器、随机状态与域缓存。
保留训练/测试日志、逐轮指标、域缓存、best/last权重及完整测试结果。
environment.txt与clustering_environment.txt分别记录训练和K-means环境；源码快照记录实际算法。
source_snapshot仍使用项目内既有数据与初始化权重，数据、S0缓存和基础权重需一并保留。

comparison.csv与调参对比报告.md每30秒随worker刷新，汇总到上级experiments.csv及实验总览.md。
历史Hard Fixed不重复训练。T02有效时补同对抗权重Hard Fixed；数值达标不等于证明Soft独立收益。
各批verification.json记录对应检查范围；仅标量调参时验证配置差异、训练源码与已验证快照的一致性。
本批是seed11探索性调参，七域测试被重复用于搜索反馈，不能据此宣称独立测试或跨seed稳定收益。

依据：历史Soft Fixed的第11至25轮首batch对抗/检测梯度比中位数约0.0859%，Hard Fixed约0.560%。
历史Soft Online刷新后平均最大归属概率由初始0.836升至约0.911至0.919；Hard Online源域下降但未见域略升。
这些是待检验机制的线索，不等于已证明的AP下降原因。
对抗训练依据：https://jmlr.org/papers/volume17/15-239/15-239.pdf
温度与软分配依据：https://people.inf.ethz.ch/arbenz/Rose98-IEEE-Proc.pdf

## 本批依据与启动顺序

T02在第一批达到七域40.958326%、未见四域27.558651%、源三域58.824560%；七域较原Soft Fixed提高1.054073个百分点，距离41%差0.041674个百分点。详见baseline/round01_soft_fixed_analysis.md，完整数值见baseline/round01_comparison.csv。

T05：只将Hard Fixed对抗权重改为0.029158658325890714，与T02匹配；不计入Soft/Online达标方案。
T06：Soft Fixed对抗权重为3*0.014579329162945357=0.043737987488836075，温度系数保持0.5；相对T02只增加对抗权重，检验相邻强度。该权重同时缩放GRL检测器梯度和判别器梯度。

实际启动使用run_manifest.json中记录的gate_gpu4.sh和gate_gpu5.sh。T05等待T03完成训练与七域评估；T06等待T04完成训练与七域评估。T06启动前若第一批已有组件候选达到41%，则记为not_run_goal_reached。等待脚本仅使用CPU，未获前序完成信号不会启动训练。

每组独立保留原始训练命令、配置、环境、源码和结果。第二批source_snapshot在正式启动前定稿，changes.patch对照第一批源码；verification.json记录训练算法文件逐一相同与标量配置检查。人工仅在第50、100轮检查。

运行资源：CPU原亲和性为0–31，当前维持该设置；调度事件的时间、具体线程与恢复记录见diagnostics/cpu_affinity_trial.json。2026-10-25夜间至26日凌晨出现明显运行减速，源验证loss与训练进程继续推进。主机采样显示内存可用约88GB、训练进程VmSwap为0，系统态CPU占用约37%–46%，TLB刷新中断采样约257万次/秒；这些读数不单独证明具体减速原因。各轮实际训练、验证和总耗时由metrics/metrics_epoch.csv记录，跨时段的墙钟耗时差异不能直接归因于组件算法。
