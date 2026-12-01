# Online有效暴露与后续验证

- [执行计划](实验计划.md)、[自动接续约定](自动接续执行约定.md)
- [任务1阶段报告](task1_stage_report.md)、[实际暴露审计](online_exposure_audit.md)
- inventory.csv：54组历史配置/权重可用轮次；refresh_event_log.csv：472条事件；checkpoint_exposure.csv：5400个epoch-end的日志暴露及权重可用性。
- locked_cohort.json：17组末轮评估、12组正式复现及6组精确历史成熟回溯；不按新未见AP调整。
- epoch100_retest/：标准末轮预测；epoch100_comparison.csv及epoch100_stage_report.md在完成后生成。
- sources/：各历史冻结配方副本；source_changes.patch记录仅保存/暴露插桩差异。
- reproductions/<ID>/<历史实验名>/epochs/epoch_NNN.pt：100轮完整训练状态；没有自动删除策略。每组checkpoint_selection.csv与evaluation_complete.json记录A/B/100。
- history_recovery/：源loss先锁定的既有55轮成熟权重评估，不重训已有状态。
- logs/、launches/、gpu_checks.jsonl：实际命令、进程、GPU/用户检查与日志。

后台入口：epoch100_controller.py完成后，reproduction_controller.py自动接续。保存功能先做T02/T05/M04/C08原版与插桩版各两轮、每轮三步的模型/EMA/优化器/RNG逐项回归，并核验历史epoch不受最新状态或best别名覆盖。

主协议：100轮seed11、原数据/初始化、源验证检测loss选检测EMA、标准单视图七域9433张；成熟窗口由实际中心/目标生效记录计算。原测试协议不变，旧结果只读，新汇总/选择/来源全部在本目录留痕。

- [任务2阶段结论](task2_stage_report.md)、[A/B/100完整对照](checkpoint_selection_comparison.md)
- [任务2后续决策](next_mechanism_decision.md)、[任务3真实源国LODO](task3_lodo_20261113/实验计划.md)
- [完整验证后的最终接续决策](next_mechanism_decision.md)
