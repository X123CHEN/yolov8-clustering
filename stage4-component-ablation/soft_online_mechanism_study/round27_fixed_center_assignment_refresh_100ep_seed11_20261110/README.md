# C10固定中心间软目标更新

以C08为直接对照，保留中心25/10日程，只在其间按已完成源轮更新当前Student原图背景软目标。初次新增q26供第27轮。固定S0/T0、目标率1、中心对齐硬分区和原FAB组；Student/图像头每批各一次原联合更新。

[实验计划](实验计划.md) · [源决策](source_decision.json) · [源码差异](source_changes.patch) · [实现核验](implementation_verification.json) · [执行记录](execution_record.json)

100轮seed11/batch12/640，最低源验证检测loss选检测EMA、标准单视图七域9433张。worker.py负责短检查、完整训练、自动评估、源特征/探针与最终核验，50轮及完成/故障事件通知。launch.py仅启动全新批次，禁止重复训练。

正式源码在source_snapshot，配置在configs/formal_run_config.json，GPU进程/用户/显存检查在launch_checks.jsonl及controller_start_check.json，阶段命令/PID在launches。源索引和固定探针划分随目录保留。checks/active复用C08配对28轮状态，仅用于全源软赋值和三步检查；正式训练从原初始化开始。

每次中心拟合或软赋值更新前后均保存refresh_snapshots/epoch_XXX_before.pt和after.pt。中心NPZ及原K-means产物保留原路径；新增赋值的源特征、距离、q、argmax、原硬分区和背景格数在domain_cache/assignment_updates；last_assignment_epoch与last_refresh_epoch分别表示目标和中心版本，均进入训练状态。源own-domain探针在所选轮实际赋值argmax上计算，initial-domain探针保持原定义。

50轮入口audit_epoch050.py只读源轨迹与缓存；完整核验verify_report.py包含8次中心拟合/67次新增赋值及选权核验。完成事件执行analyze_completed.py，与C08做同图源探针对照。旧T/M/C产物保持。
