# C01共享类别条件ROI域对抗

直接对照M04，性能参照T02。源码冻结于source_snapshot/，配置位于configs/C01_online_class_conditional.json，新增模块为class_conditional.py，修改差异见source_changes.patch。

共享判别器516→128→2：feat3 GT ROI均值512维拼接真实类别one-hot4维，GRL只作用于ROI特征，目标为所属图像当前软域目标并detach；ROI损失先按图像内均值再按batch图像均值。新增66434参数，只在训练使用。

新增固定权重0.22017749279966878，来自96张源训练图像/8个batch的训练态初始化梯度范数中位数量级匹配。无优化器更新，不搜索权重，不使用未见域AP。原图像级对抗权重0.029158658325890714、FAB权重0.3不变。

100轮seed11/batch12/640，固定实际温度111.03002952565828，Student25/10刷新，软目标率1；最低源验证检测loss选检测EMA，标准七域9433张评估，不加TTA。

检查产物：objective_verification.json、implementation_verification.json、startup_verification.json、weight_calibration.json/csv。零新增权重的三步复现中，原Student/EMA/判别器/优化器/随机状态精确一致；完整源刷新、非零分支和断点续训均验证通过。

正式训练目录C01_online_class_conditional/，保留training_state.pt、best_training_state.pt、best/last检测EMA、原指标与额外条件损失/梯度记录。refresh_snapshots/保存25/35/.../95轮前后完整状态、S0和源特征；刷新后首个batch保留实际和假设域分组的triplet索引。

training_worker.py启动信息在../launches/formal_worker.json；各GPU子任务启动前检查记录在launch_checks.jsonl。status.json记录当前阶段；第50轮和最终完成各一次事件通知。完成后输出上级final_results.md、final_comparison.csv、final_per_domain.csv及final_per_class.csv；不据结果追加网格。
