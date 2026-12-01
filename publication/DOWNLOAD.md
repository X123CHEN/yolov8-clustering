# 下载与使用归档

完整附件位于本仓库Release：

https://github.com/X123CHEN/yolov8-clustering/releases/tag/snapshot-20261130-complete

Git仓库可直接阅读代码、配置和汇总结果。模型、图像、大型特征及逐图评估文件位于Release附件；GitHub的Source code ZIP不自动包含这些附件。

## 恢复目录

检出snapshot-20261130-complete或下载对应源码，在仓库根目录解压所需附件。各tar.gz均为独立压缩包，内部使用项目相对路径，无需拼接分卷：

```bash
# 假设已将Release的tar.gz附件下载到仓库外的../release-assets
for archive in ../release-assets/*.tar.gz; do
    tar -xzf "$archive" -C .
done
```

weights为best、末轮及已报告结果对应模型；dataset-images为实际使用的图像；artifacts为大型特征、日志和结果；selected-states为已有记录引用的训练/诊断状态；per-image-evaluation为逐图预测和真值等原始评估输出。源码整包以source-snapshot.tar.gz.part001、part002、part003分卷保存；使用Git源码时无需下载源码分卷。仅从Release恢复时，先按下节拼接并解压源码，再解压其他附件。

所有文件按原内容归档，未新增训练或评估适配器。已有配置、数据TXT、启动脚本和部分文档仍保存原绝对路径/data4/czh/...；在其他机器上需要按原运行配置适配本地路径。S1/S2保留上次快照的snapshot/replay.py迁移入口；新阶段应读取各批冻结源码和配置，不能将当前根目录默认预设代替历史配方。

发布过程只核对材料和上传文件，没有重新训练、推理或评估。归档的CSV/JSON与报告是原有结果；跨GPU、CUDA/cuDNN从头训练不保证数值逐位一致。

## 仅从Release恢复完整源码

下载三个source-snapshot.tar.gz.part分卷及需要的其他附件。在附件目录的同级位置执行：

```bash
mkdir -p restored-project
cat release-assets/source-snapshot.tar.gz.part* | tar -xz -C restored-project
for archive in release-assets/*.tar.gz; do
    tar -xzf "$archive" -C restored-project
done
```

源码分卷需要按编号拼接；其余tar.gz均为独立压缩包。不要将单个源码分卷直接交给tar。
