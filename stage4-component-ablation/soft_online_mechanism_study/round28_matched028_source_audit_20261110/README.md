# C08/C10同28轮EMA源审计

正式C10仍按源验证loss选26轮，未经历新增赋值。此处仅分析实际经历q26/q27的同28轮EMA源表示，复用C08既有全部源特征，不补选权重或评估替代权重AP。

[实验计划](实验计划.md) · [固定源配置](diagnosis_config.json) · [正式干预覆盖](formal_exposure_verification.json) · [执行记录](controller_launch.json)

worker.py并行接续round29既有目标CPU分析和本批唯一新增源特征提取，再运行原固定源探针与配对图像bootstrap，完成后一次性通知本会话。源提取GPU启动检查见GPU_checks.jsonl，阶段命令/PID见launches，全部日志保留。源模型明确为C10 epoch028_before.pt中的检测EMA；正式权重、源码与评估不修改。
