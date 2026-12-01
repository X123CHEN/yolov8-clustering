# 第三阶段 Soft / Online K-way 实验

潜在域 K=2 + 单 K-way 判别器；Hard/Soft × Fixed/Online 配对消融。

| GPU | 实验 | screen |
|---:|---|---|
| 0 | A_hard_fixed | s3_A_gpu0_20261016_175055 |
| 1 | B_soft_fixed | s3_B_gpu1_20261016_175055 |
| 2 | C_hard_online | s3_C_gpu2_20261016_175055 |
| 3 | D_soft_online | s3_D_gpu3_20261016_175055 |

## 训练与选权重

- 四组从 `model_data/yolov8_s.pth` 初始化，seed11、100轮、batch12、640输入、FP32；warmup计入100轮。
- 训练沿用 Stage-2 100轮冻结代码配方：Unique源训练12,742张、每轮1,062步，源验证1,592张；保留原单图增强与100轮余弦日程。
- 域损失系数固定为0.014579329162945357，Triplet总权重0.3；单K-way、GRL调度、优化器和EMA沿用历史配置。
- 固定Stage-2 Triplet域分组；域对抗标签使用独立缓存，不改变图片采样顺序或Triplet挖掘分组。
- 最低按图片数加权的源验证检测loss选择EMA权重。当前Student负责Online聚类。
- A/B的特征和域标签缓存全程固定；B/D温度均为 `0.5 × median(ΔStage0) = 111.03002952565828`，训练期间固定。
- C/D完成第10轮后首次更新，供第11轮使用，之后在完成15、20、…、95轮后更新。更新不增加训练optimizer步数。
- C/D分别提取各自Student的源训练feat1，使用相同普通K-Means更新规则，不要求中心数值相同。
- 风格提取使用RGB、BICUBIC直接缩放640、FP32 /255、空间标准差correction=1、eval/no_grad；沿用Stage-0 scaler。聚类不含源验证或任何目标域。
- K-Means：K=2、k-means++、n_init=10、random_state=2、max_iter=300、tol=1e-4、Lloyd；新标签按与上一版硬标签的一致度对齐，平局保留原编号。
- 聚类完成后重新计算到新中心的距离和硬/软标签，按image_index.json中的路径索引缓存；标签和中心均不参与反向传播。

## 标准七域测试

每组100轮完成后，在自己的GPU上自动测试最低源验证loss选出的EMA权重。评估代码直接复用Stage-2 100轮的StandardConfidenceYOLO及标准解码器。

- 最大类别sigmoid置信度；候选门限0.001；按类别NMS IoU=0.5。
- P/R/F1固定分数门限0.5，不用于AP候选过滤。
- 640×640直接缩放，letterbox=False，无TTA。
- 原七域test_all.txt，共9,433张；全精度坐标。
- 主指标：七域等权平均VOC AP50；未见四域均值另列；COCO AP50/AP50:95单独报告。
- VOC使用inclusive像素IoU和连续AP；COCO使用continuous xywh及原pycocotools评估。
- 目标测试结果不参与温度、checkpoint、更新间隔或方法参数选择。

## 目录

- `run_manifest.json`、`configs/`：协议与四组请求配置。
- `source_snapshot/`：本次冻结运行源码，保留历史检测和评估实现。
- `diagnostic/`：源训练距离、margin、软归属和温度敏感性。
- `checks/`、`verification.json`：历史A回归及四种配置执行验证；均为独立短跑产物。
- `A_hard_fixed/`等：正式权重、training.log、testing.log、worker.log、epoch_audit.jsonl、metrics/。
- `domain_cache/epoch_*.npz`：每版中心、距离、硬/软标签；image_index.json给出图像顺序；refresh_metrics.jsonl记录漂移与耗时。
- `training_state.pt`：Student、EMA、判别器、优化器、随机状态、global_step与当前聚类缓存，支持本组恢复。
- `status.json`、`comparison.csv`、`domain_metrics.csv`、`paired_differences.csv`、`四组实验对比报告.md`：状态、指标、成本与配对差分。

配对差分使用本轮A；历史Stage-2结果单独参照。历史YOLO baseline为国家Repeat采样的仅检测实验，每轮18,960次图片出现，不属于本轮Unique的严格配对对照。

## 查看与恢复

```bash
screen -ls
screen -r s3_A_gpu0_20261016_175055
tail -f A_hard_fixed/training.log
```

从本套件目录刷新进度报告：

```bash
/data4/czh/anaconda3/envs/yolo_dg/bin/python source_snapshot/run_stage3.py new_experiments.stage3_soft_online.report --suite .
```

某组训练中断后，在对应GPU重新运行该组worker；已有training_state.pt时自动从完整状态恢复，完成后自动进行标准测试。恢复命令保存在 `launch_logs/<实验名>.sh`。

## 结果解释

B−A：Fixed下的Soft收益；C−A：Hard下的Online收益；D−C：Online下的Soft收益；D−B：Soft下的Online收益；D−A：联合收益。四组使用同一seed，本轮不报告多seed统计或显著性结论。

## 复现审查

A与Stage-2对应基线终值相差−0.5796 pp。共同训练配方与标准测试口径一致；确定性同卡200步状态逐位一致，正式后端同方法重复存在数值分叉。组件贡献和耗时优势需受控配对重复验证。证据见[复现审查报告](audits/reproducibility_20261017/复现审查报告.md)。
