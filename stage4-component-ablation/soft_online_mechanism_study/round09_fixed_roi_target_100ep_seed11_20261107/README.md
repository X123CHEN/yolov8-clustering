# ROI目标刷新匹配对照

[实验计划](实验计划.md)定义假设和唯一改动；source_snapshot与source_changes.patch保留C01对照关系。worker.py执行短检查、100轮、标准七域、源ROI探针及最终核验；launch_checks.jsonl、launches与logs记录每次作业。初始ROI目标单独保存，刷新首batch同时记录ROI固定目标和图像Online目标。
