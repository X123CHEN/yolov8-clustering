# Soft/Online 调参：round04_calibration_100ep_seed11_20261028

执行范围：两组已完成100轮训练，现按用户安排补做标准七域9433张测试，分别使用源验证检测loss选出的第24轮、第25轮检测EMA权重。测试由launch_logs/test_only.py独立执行，沿用source_snapshot中的原评估器与协议；结果自动汇总，完成后停止，后续调参保持暂停。执行记录见runtime_control.json，测试设备映射见testing_hardware.json。

目标为七域等权VOC AP50至少41%，以原始数值all7_voc_map50>=0.41判断。
固定seed11、100轮、batch12、workers8、Unique、初始化、FAB分组、SGD/Adam、确定性后端与标准七域测试。
以最低源验证检测loss选检测EMA。训练与聚类仅使用源训练数据，验证与测试不拟合聚类。

GPU4：Soft Fixed 权重2倍温度0.625
GPU5：Soft Online 对抗权重2倍
本次每卡运行一组已完成训练的权重测试；不接续新的训练任务。
统一入口为source_snapshot/train_components.py；源码与配置在prepare时冻结，后续根目录改动不影响本批。
各组仅调整域对抗权重或软目标温度，具体对照与假设见experiment_record.json。训练与聚类算法沿用第一批源码。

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

## 本批因果对照与依据

五个Soft Fixed强度中2倍的七域最高，仍为40.958326%；较低温度0.25在第一批降低七域AP。同权重2倍下Soft比Hard高0.772813个百分点，已有T05可作本批共同权重的Hard Fixed对照。依据与完整数值见baseline/第三批结论.md及各批comparison.csv。

| 候选 | 直接对照 | 相对直接对照的唯一变化 |
|---|---|---|
| T09 Soft Fixed，权重2倍、温度系数0.625 | T02 Soft Fixed，权重2倍、温度系数0.5 | 温度系数提高25% |
| T10 Soft Online，权重2倍 | 原D Soft Online，权重1倍 | 对抗权重加倍 |
| T10 Soft Online，权重2倍 | T02 Soft Fixed，权重2倍 | 启用原Online更新 |

T09初始温度138.78753690707285，平均最大归属概率0.801402、标签熵0.435695；原0.5系数对应111.03002952565828、0.835551和0.373610。数值来自完整12742张源训练S0特征，详见diagnostics/initial_targets.json。提高温度保留有区分度的软分配，用于检验边界软化与对抗强度的交互，不保证AP必然提高。

T10保留原温度系数0.5、固定温度模式、完成10、15、…、95轮后的硬K-means更新、固定S0 scaler与原FAB分组。动态温度与间隔10轮不加入本候选。训练与聚类算法文件和第一批相同，仅有标量配置及编排、记录代码变化。

T05与本批均使用相同2倍权重；Hard Fixed不使用软温度，故可复用同一Hard对照。T10对T02的差值用于解释Soft条件下的Online增量；缺少同权重Hard Online时，不据此拆分Online条件下Soft的独立贡献。

100轮、seed11、总batch12、workers8、源验证检测loss选EMA与标准七域评估保持固定。人工按50、100轮节点检查，输入、源码、配置、环境、日志、权重和结果独立保存。

本批训练启动时系统可见7张GPU，枚举顺序与旧批次不同；实际使用当前系统编号4、5，均为RTX 2080 Ti。训练时GPU4的UUID为GPU-fc3f624b-2372-0a08-ab7a-1a3e80dfc70d、PCI地址84:00.0；训练时GPU5为GPU-be27f98f-bb91-b712-0823-5e26c700058b、PCI地址87:00.0。实际驱动、进程与设备映射见hardware.json和launch_verification.json，历史批次保持各自原始记录。

七域测试启动时系统已恢复8张GPU；测试使用当时系统编号4、5，UUID分别为GPU-f637ace8-f70c-f0f7-f2bd-099a1b675a89、GPU-fc3f624b-2372-0a08-ab7a-1a3e80dfc70d。训练设备记录保持原样，测试设备另见testing_hardware.json。
