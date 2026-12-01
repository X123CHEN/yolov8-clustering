# S4 Soft 完整重放

只运行 `03_latent_kway_soft_fixed`，从基础预训练权重重新初始化，完整训练100轮，随后自动测试best检测EMA并比较原运行产物。

原实验：`../controlled_100ep_seed11_20261018_171850/03_latent_kway_soft_fixed`。

使用原GPU 5及`/data4/czh/anaconda3/envs/yolo_dg/bin/python`；seed11、batch12、workers8、Unique、固定软标签、固定中心、FAB和原对抗权重。全局确定性算法开启，cuDNN benchmark关闭，cuBLAS工作区`:4096:8`。72个存档源码文件原样复制，训练与评估实现未修改，worker播种保持原行为。

`status.json`每30秒更新阶段、已完成轮数和最早逐轮指标差异。训练日志位于`03_latent_kway_soft_fixed/training.log`；测试日志位于同目录`testing.log`。后台screen为`s4_soft_replay_20261019_233639`。

测试沿用存档标准置信度解码器、七域9433张图片、confidence=0.001、NMS IoU=0.5、resize640且不使用letterbox或TTA。

训练和测试完成后自动生成`replay_comparison.json`与`重放对比报告.md`，比较逐轮数值指标、梯度与域审计、best选权、best和最终权重、最终优化器/RNG等训练状态、评估协议与七域结果。耗时和显存统计单列，不要求相等。原实验未保留每轮模型参数，参数逐位比较仅覆盖现存检查点。

本次不自动断点续训；若中断，先检查中断位置再决定如何继续，以免把恢复路径混入不间断重放。
