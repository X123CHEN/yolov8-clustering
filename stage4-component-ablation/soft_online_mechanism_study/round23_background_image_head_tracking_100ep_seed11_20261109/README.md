# C09原图像域头预优化验证

以C08直接对照，依据round22源图像头适应诊断，第26轮起每批增加一次detached完整feat3/实际软目标的原图像域头预优化，额外BN运行缓冲恢复；前25轮保持。完整从头100轮seed11，源验证检测loss选检测EMA，标准单视图七域9433张。

[实验计划](实验计划.md) · [源依据](source_decision.json) · [源码差异](source_changes.patch) · [实现核验](implementation_verification.json) · [执行记录](execution_record.json)

后台worker.py完成训练→自动标准测试→源特征/探针→完整核验，50轮及完成/故障事件通知本会话。既存短检查已完成，不重新运行；launch.py用于全新批次启动。每阶段仅使用启动前确认空闲的GPU0/1/4/5。

正式源码与配置在source_snapshot；GPU命令及PID在launches，启动时进程/用户/显存记录在launch_checks.jsonl及controller_start_check.json。checks/active源于C08第28轮配对状态，仅用于第29轮三步检查；正式训练从原初始化开始，未复用短检查状态。背景全源刷新校验复用未改动的C08实现检查与round19掩码记录。原T/M/C结果保留。

## 源探针与后处理

源图像顺序见image_index.json，固定探针划分见image_split.json；与C08直接对照同一协议，来源及正式缓存/源训练列表对应见[source_protocol.json](source_protocol.json)。正式训练及标准七域完成后，resume_postprocessing.py接续缺失的源特征、探针和最终核验，已完成步骤直接复用。启动入口launch_postprocessing.py保留重复进程检查，GPU阶段仍逐次检查授权空闲卡；命令与PID见postprocessing_launch.json，阶段日志继续保留。
