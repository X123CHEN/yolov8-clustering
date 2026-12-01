# 原版 D 与双 EMA 实验

两组从 `model_data/yolov8_s.pth` 初始化，seed11、100轮、batch12、Unique源训练12,742张、源验证1,592张。检测损失、FAB Triplet、单K-way判别器、GRL和优化器沿用历史配置。

- E_original_D：当前Student提取风格特征，周期性执行全量软中心更新，动态温度。
- F_original_D_center_teacher_EMA：相同流程，风格特征来自Teacher，并对软中心提议做中心EMA。

## 聚类规则

初始中心、256维风格缓存、固定scaler沿用历史源域产物。初始软目标的温度为距离差中位数，系数1.0。前10轮固定初始目标；完成10、15、…、95轮后刷新。

每次刷新：使用当前编码器无增强提取全部源训练特征；在旧中心下计算距离、温度中位数和软归属；执行一次全量软加权M步；F再按 `c = 0.5*c_old + 0.5*c_proposed` 平滑；按与上轮硬分配的最大重合对齐编号；基于最终中心重新计算距离、温度和软目标。一次刷新只有一个M步，不额外迭代至收敛。

Teacher仅复制Student的stem/dark2/dark3，初始参数相同；每个Student优化步后按 `theta_T = 0.999*theta_T + 0.001*theta_S` 更新浮点参数及BN浮点buffer，整数计数复制Student。Teacher始终eval、无梯度，仅提取聚类特征；其状态及更新步数随训练checkpoint保存。

现有检测模型EMA继续独立更新，并按最低源验证检测loss选择检测EMA权重。FAB Triplet分组保持历史固定标签，软目标及中心不参与反向传播。

## 连续性与结果解释

本批两组统一开启确定性算法、关闭cuDNN benchmark、使用确定性cuDNN及固定cuBLAS配置。历史正式实验未采用同一确定性后端，耗时不作为直接算法速度对照。

训练完成后自动用既有评估器运行7域共9,433张图片：类别置信度0.001、NMS IoU 0.5、P/R/F1阈值0.5、resize640、无letterbox、无TTA。主表保留Avg.7 VOC，同时单独报告未见四域与COCO指标。目标域数据不参与聚类和超参数/权重选择。

本批F−E仅衡量中心EMA与Teacher EMA的联合增量。两组均是原版软中心/动态温度方法，不是历史四组中的实际D；一个seed不支持统计显著性结论。

进度见 `status.json`、各实验 `training.log` 和 `metrics/metrics_epoch.csv`；结束后自动更新 `两组实验对比报告.md`、`comparison.csv`、`domain_metrics.csv`、`paired_differences.csv`。
