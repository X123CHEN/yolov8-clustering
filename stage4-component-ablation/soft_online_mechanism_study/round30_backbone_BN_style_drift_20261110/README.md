# 骨干参数与BN运行统计的域描述分解

实际W26/BN26、W27/BN27源特征和目标复用；仅新增两种交叉状态，所有可学习参数含BN affine来自W轮，仅骨干运行缓冲来自BN轮。固定原图源输入、GT背景掩码、S0/25轮中心/T0，不改正式权重、缓存和选权。

[实验计划](实验计划.md) · [固定配置](diagnosis_config.json) · [启动记录](launches) · [完成控制器](completion_controller.json)

extract_cross.py由run_gpu.py在检查授权空闲卡后启动；实际和交叉特征均只作源诊断。report.py汇总两种变更顺序下的几何与语义，finish_and_notify.py等待现有提取、生成报告并一次性通知。源状态和目标来自独立保存的C10刷新前快照，不再提取实际基线。日志完整保留，不进行模型轮询。
