# Soft/Online 第一批调参

本批四组已全部完成，结果与后续依据见[第一批结论](第一批结论.md)。

目标为七域等权VOC AP50至少41%，以原始数值all7_voc_map50>=0.41判断。
固定seed11、100轮、batch12、workers8、Unique、初始化、FAB分组、SGD/Adam、确定性后端与标准七域测试。
以最低源验证检测loss选检测EMA。训练与聚类仅使用源训练数据，验证与测试不拟合聚类。

GPU4依次运行T01温度0.25、T03刷新间隔10轮；GPU5依次运行T02对抗权重2倍、T04在线动态温度。
每个任务完成训练及七域测试后，队列才运行下一组。失败停止该卡队列，检查进程与状态后处理。
统一入口为source_snapshot/train_components.py；源码与配置在prepare时冻结，后续根目录改动不影响本批。
T04每次硬K-means刷新后设置T=0.5*median(|d0-d1|)，刷新间固定；不引入软中心、Teacher或中心EMA。

各实验experiment_record.json记录假设、相对对照的改动、完整配置、启动脚本与历史评估协议。
run_config.json记录实际训练参数；training_state.pt保存模型、EMA、优化器、随机状态与域缓存。
保留训练/测试日志、逐轮指标、域缓存、best/last权重及完整测试结果。
environment.txt与clustering_environment.txt分别记录训练和K-means环境；源码快照记录实际算法。
source_snapshot仍使用项目内既有数据与初始化权重，数据、S0缓存和基础权重需一并保留。

comparison.csv与调参对比报告.md每30秒随worker刷新，汇总到上级experiments.csv及实验总览.md。
历史Hard Fixed不重复训练。T02有效时补同对抗权重Hard Fixed；数值达标不等于证明Soft独立收益。
验证检查覆盖默认行为与历史快照的短程数值一致、两个Soft候选、动态温度及恢复、刷新间隔与标准解码器。
本批是seed11探索性调参，七域测试被重复用于搜索反馈，不能据此宣称独立测试或跨seed稳定收益。

训练过程诊断：[首轮对照与指标解释](diagnostics/epoch001_comparison.md)、[第50轮对照](diagnostics/epoch050_comparison.md)、[Soft Fixed完整结果与后续决策](diagnostics/soft_fixed_final.md)。跨历史实验比较梯度时采用相同的每轮首batch采样点；不同温度的域交叉熵结合软标签熵解释。

在线实验过程：[Hard Online与Soft Online第50轮对照](diagnostics/online_epoch050_comparison.md)。

依据：历史Soft Fixed的第11至25轮首batch对抗/检测梯度比中位数约0.0859%，Hard Fixed约0.560%。
历史Soft Online刷新后平均最大归属概率由初始0.836升至约0.911至0.919；Hard Online源域下降但未见域略升。
这些是待检验机制的线索，不等于已证明的AP下降原因。
对抗训练依据：https://jmlr.org/papers/volume17/15-239/15-239.pdf
温度与软分配依据：https://people.inf.ethz.ch/arbenz/Rose98-IEEE-Proc.pdf
