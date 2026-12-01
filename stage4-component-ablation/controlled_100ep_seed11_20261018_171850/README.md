# 统一协议四组组件实验

| GPU | 实验目录 | 训练目标 |
|---:|---|---|
| 0 | `00_detector_only` | 仅检测，无专家、判别器、GRL及Triplet |
| 1 | `01_latent_multi_unique` | 检测＋0.7×双专家LSGAN对抗＋0.3×FAB |
| 4 | `02_latent_kway_hard` | 检测＋单K=2判别器Hard CE/GRL＋0.3×FAB |
| 5 | `03_latent_kway_soft_fixed` | 检测＋单K=2判别器Soft CE/GRL＋0.3×FAB |

## 共同协议

四组均从 `model_data/yolov8_s.pth` 独立初始化。seed11、100轮、总batch12、workers8、640输入、FP32、Unique源训练12,742张、完整源验证1,592张，每轮1,062步。基线使用与其他组完全相同的图像列表和增强，不采用历史Repeat基线。源域标签只在辅助分支启用时影响损失。

检测器、检测损失、对象特征提取、Triplet挖掘、SGD/Adam及100轮LR日程采用历史源码。关闭Mosaic/MixUp/FFT/MixStyle，保留原单图增强。Student梯度裁剪范数2.0。所有组保留相同的检测EMA；源验证检测loss最低者选为best。

K-way域权重固定0.014579329162945357，GRL采用原全步数调度；不重新标定或使用目标域调参。Soft固定Stage0特征、scaler、K=2中心及温度111.03002952565828，从第1轮使用；没有Online、Teacher或中心EMA。三组FAB始终使用相同固定硬域分组。纯检测基线不调用FAB，也不创建专家、域判别器或其优化器。

四组共同开启 `torch.use_deterministic_algorithms(True)`，关闭cuDNN benchmark，使用确定性cuDNN，设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。确定性后端与历史正式运行不同，历史终值作为参照单列。

## 测试与结果

各组100轮完成后自动测试其best检测EMA，标准七域共9,433张：类别置信度0.001、按类别NMS IoU0.5、P/R/F1分数门限0.5、resize640、无letterbox、无TTA。主表七域等权VOC AP50，另列源三域、未见四域及COCO AP50/AP50:95。

`四组实验对比报告.md`、`comparison.csv`、`domain_metrics.csv`、`paired_differences.csv` 随worker进度更新。`historical/`汇总此前L/M2/K/A/B五组结果，来源见sources.json；历史差异不混入本批组件差分。

纯检测→多专家比较同时加入对抗与FAB；多专家→Hard K-way替换整个对抗模块；Hard→Soft只改变固定域监督目标。当前为一个配对seed，用于同批复核，稳定结论仍需重复实验。

## 查看、恢复与归档

`status.json`给出screen及GPU映射。每个实验保存training.log、testing.log、worker.log、metrics/metrics_epoch.csv、epoch_audit.jsonl、best_checkpoint.json和完整training_state.pt。`source_snapshot/`为本批实际执行代码，`checks/`只保存启动前验证。

查看screen：`screen -ls`。重新执行对应 `launch_logs/<实验名>.sh` 可从完整training_state.pt恢复本组；启动前确认本组已有进程已退出。手工刷新报告：

```bash
/data4/czh/anaconda3/envs/yolo_dg/bin/python source_snapshot/run_components.py new_experiments.component_ablation.workflow report --suite .
```
