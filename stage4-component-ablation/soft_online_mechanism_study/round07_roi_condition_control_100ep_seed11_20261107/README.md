# C02类别输入匹配对照

已通过实现检查，在GPU5进行100轮seed11训练。每次GPU任务前核验0/1/4/5进程、用户、显存及利用率，仅用空闲卡。

[实验计划](实验计划.md) · [实际状态](status.json) · [实现检查](implementation_verification.json) · [源码差异](source_changes.patch)

C01直接对照：/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_mechanism_study/semantic_conditional_study_20261106/final_results.md。ROI头仍516→128→2，固定权重0.22017749279966878，仅将4维类别one-hot改为4维常零。零权重检查按历史参考num_workers=0精确复现三步；非零检查及正式训练使用num_workers=8，与C01正式协议一致。

源码在source_snapshot/，配置在configs/，GPU检查在launch_checks.jsonl，命令/PID在launches/，日志在logs/，训练产物在C02_online_unconditional_roi/。worker.py自动接续标准七域、源ROI特征、固定探针和verify_report.py，50/100轮各一次通知。

独立复现使用study_reference.json记录的Python环境，入口：`python source_snapshot/train_components.py --experiment C02_online_unconditional_roi --results_path <新目录>`；启动前必须检查授权卡，避免覆盖已有结果。正式评估参数和源探针协议随快照和脚本保存。
