# 统一训练入口与组件配置

训练入口：项目根目录 `train_components.py`。唯一组件配置：根目录 `component_config.py`。
训练循环：`new_experiments/component_ablation/training.py`。

## 独立组件

| 配置项 | 可选值 | 作用 |
|---|---|---|
| domain_partition | country / latent | 初始域划分 |
| adversary | none / multi_expert / kway | 关闭对抗、多专家、单K-way |
| fab | False / True | 独立启停FAB；始终使用原始硬标签分组 |
| soft_assignment | False / True | K-way硬交叉熵 / 距离软目标交叉熵 |
| online_clustering | False / True | 固定目标 / 周期性源训练重聚类 |

Soft和Online当前支持潜在域K-way。旧四组硬域预设仍保留；K-way结构统一用`adversary='kway'`表示。
关闭对抗须将adversarial_weight设为0。训练参数集中在COMMON，单组在EXPERIMENTS中覆盖。

## Soft / Online 四组

| 实验 | Soft | Online | GPU | 排队顺序 |
|---|---|---|---:|---|
| A_hard_fixed | 关 | 关 | 4 | B完成训练与评估后 |
| B_soft_fixed | 开 | 关 | 4 | 首先运行 |
| C_hard_online | 关 | 开 | 5 | 首先运行 |
| D_soft_online | 开 | 开 | 5 | C完成训练与评估后 |

四组均从同一基座权重初始化；无继续训练已有Hard最佳权重的步骤。
共同设置：seed11、100轮、Unique源训练12742张、源验证1592张、batch12、workers8、FP32、640输入。
沿用S4确定性后端、SGD/Adam、GRL日程、对抗权重0.014579329162945357、FAB权重0.3、增强与worker播种。
最低源验证检测loss选择检测EMA。主指标为未见四域等权VOC AP50，同时报告七域、源三域、逐域及COCO。
最终测试为标准七域9433张、类别置信度0.001、NMS0.5、直接resize、无TTA；训练源验证AP只作历史日志。

Soft基于S0固定scaler下的feat1通道均值/标准差与K=2中心的平方欧氏距离，q=softmax(-distance/tau)。
温度为初始源训练距离差中位数的0.5倍，约111.0300，全程固定。q按图片索引缓存，detach后监督域判别器。
Soft表示软域分配，中心仍由普通K-means拟合，不采用软M步。

Online完成第10轮后首次刷新，随后完成15、20、…、95轮后刷新，共18次。
用当前非EMA Student在eval/inference模式提取全源训练集无增强风格特征；固定S0 scaler、K=2、
k-means++、n_init10、random_state2、max_iter300、tol1e-4、Lloyd算法。
按同一图片新旧标签重叠对齐簇编号，再缓存硬标签或软概率；保留判别器及优化器状态。
刷新保留模型模式和训练随机状态；FAB标签不刷新。验证和测试图片不进入特征提取或聚类。
本组不引入Teacher EMA、中心EMA或动态温度。

## 准备、验证与启动

将下列绝对输出目录替换为一个新的目录：

```bash
/data4/czh/anaconda3/envs/yolo_dg/bin/python -m new_experiments.component_ablation.workflow prepare \
  --suite /absolute/path/to/new_suite --experiment-group soft_online
/data4/czh/anaconda3/envs/yolo_dg/bin/python -m new_experiments.component_ablation.workflow verify \
  --suite /absolute/path/to/new_suite
/data4/czh/anaconda3/envs/yolo_dg/bin/python -m new_experiments.component_ablation.workflow launch \
  --suite /absolute/path/to/new_suite
```

prepare冻结当前组件代码、配置及已验证S4共享依赖。正式worker使用本批source_snapshot，后续修改根目录不会影响已准备的批次。
launch创建两个screen。每个screen依次运行该卡队列中的训练与标准评估；失败时停止该卡后续组。
RUN_QUEUES定义顺序，EXPERIMENTS定义GPU；同一队列的GPU必须一致。旧四组使用`--experiment-group hard`。

单组也使用同一入口：

```bash
/data4/czh/anaconda3/envs/yolo_dg/bin/python train_components.py \
  --experiment B_soft_fixed --results_path /absolute/path/to/new_suite
```

显式CUDA_VISIBLE_DEVICES优先于配置GPU。断点恢复使用相同批次快照、相同参数并追加`--resume`。
每轮末保存模型、EMA、优化器、RNG、中心、目标缓存和刷新轮次；恢复不重复已完成的刷新。

## 验证与产物

verification.json记录：四组同初始化、Hard/Soft对历史S4的20步状态一致、首次刷新前A=C/B=D、
one-hot软硬损失/梯度一致、soft目标stopgrad、正式18次刷新日程、全源刷新、刷新前后断点恢复、标准评估协议。
断点检查仅在检查进程内将预热缩短为1轮；正式配置仍为10轮。

status.json及四组实验对比报告.md自动更新；comparison.csv、domain_metrics.csv、paired_differences.csv保留数值。
每组domain_cache/refresh_metrics.jsonl记录中心位移、簇大小、标签变化率、软分配漂移、熵、最大概率与刷新成本。
epoch_audit.jsonl记录固定FAB域分布、当前对抗混淆矩阵、软目标统计及梯度诊断。

报告B−A、C−A、D−B、D−C、D−A及交互项D−C−B+A。单seed不能支持跨seed稳定收益；
解释最佳权重时仅使用选中轮次之前的刷新记录，耗时需包含Online额外源训练特征提取与聚类成本。
