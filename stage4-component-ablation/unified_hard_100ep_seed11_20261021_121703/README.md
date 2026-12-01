# 统一入口四组硬域实验

训练入口为source_snapshot/train_components.py；唯一组件配置为source_snapshot/component_config.py。
GPU0纯检测、GPU1国家域多专家、GPU2潜在域多专家、GPU3潜在域Hard K-way，各用独立screen。
所有组Unique12742张，完整源验证1592张，100轮、seed11、总batch12、workers8、FP32、640输入。
采用S4确定性后端、检测EMA、最低源验证检测loss选权，以及相同SGD/Adam和100轮余弦学习率。
保留S4 worker播种及增强规则；本批不混入播种修复。无Soft、在线更新、Teacher或中心EMA。

未见四域等权VOC AP50为主要判断指标，同时报告七域、源三域、逐域VOC及COCO指标。
完成训练后自动测试best检测EMA，标准七域9433张，confidence0.001、NMS0.5、无letterbox、无TTA。
训练过程源验证AP仅沿用S4日志口径，最终测试显式使用存档标准解码器。

国家域与潜在域多专家比较改变域划分、专家数量及FAB分组；多专家至K-way替换整个对抗模块。
纯检测至DG方案共同增加对抗与FAB，不支持独立FAB贡献结论。本批为单个配对seed。

status.json每30秒更新；各组training.log/testing.log记录运行。
四组实验对比报告.md、comparison.csv、domain_metrics.csv及paired_differences.csv自动更新。
verification.json记录短程数值一致性、组件开关和标准解码器检查；launch_verification.json记录正式首批核验。
