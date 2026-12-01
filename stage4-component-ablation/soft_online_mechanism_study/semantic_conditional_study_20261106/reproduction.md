# 运行与复现

工作目录为本文件所在目录。所有聚类解释与探针只使用源训练数据，seed11。依赖版本见environment_cpu.json及features/<实验>/completion.json；原检测代码版本使用inventory.csv指向的冻结源码。

统计环境：`/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage0-latent_domain_analysis/.venv/bin/python`，NumPy/Scikit-learn/SciPy/Matplotlib/Pillow。

GPU环境：`/data4/czh/anaconda3/envs/yolo_dg/bin/python`，PyTorch 2.1.1+cu121、NumPy 1.26.4、Pillow。

1. `prepare.py`盘点44组并保存统一图像划分与study_config.json。
2. `semantic_audit.py`生成逐版本国家/图像类别/实例类别表、条件置换和代表图像；`report_semantics.py`汇总语义与FAB标签关系报告。
3. `launch_features.py`在启动前检查最新授权GPU0、1、4、5并选择空闲卡提取；已完成模型跳过。逐模型命令见feature_jobs.json，原始权重严格载入，特征仅做冻结前向。
4. `analyze_features.py --experiment T02`，其余M04/T05/T25同样运行。CPU使用`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2`。所有标准化器仅在train拟合，C=1固定，不做参数搜索。
5. `conditional_directions.py`生成主模型同类别域偏移方向的图像分组bootstrap；`report_features.py`合并四模型报告。

ROI池化与保留的pooled_objects在分数边界、图像边缘和零宽输入上的精确对照记录于pooling_verification.json。实际分析排除面积非正GT框，归一化xyxy先变换为float32 xywh，再按原实现floor/ceil取格点均值。

T05 Hard Fixed不生成DomainTargetCache；其源图像清单由run_config.train_txt按原入口解析为canonical路径，域标签由原final_cluster_labels.csv的owners确定，未伪造在线缓存。

原检测训练使用全部源训练图像，本研究held-out仅指探针划分。条件互信息、国家关联、投影重叠或域探针分数不能作为潜在域质量真值或因果证据。

## 唯一模型验证

`model_validation/source_snapshot`是从M04独立复制的源码。`source_changes.patch`记录配置/训练循环差异，新增模块为`new_experiments/component_ablation/class_conditional.py`。原latent_domain.py、FAB、数据、检测模型/损失及标准评估代码逐字保持。

`check_conditional.py`验证detach/GRL符号/类别条件/图像归一化/空ROI；`verify_implementation.py`验证零权重下原M04三步Student、EMA、原判别器、优化器及随机状态完全一致，并检查非零损失、完整源刷新、快照和续训。短检查均只用新目录checks/。

`calibrate_weight.py`使用固定96张源训练图像、训练态初始化副本、GRL=1，不更新优化器；新增权重按原权重×两路feat3梯度范数中位数之比固定为0.22017749279966878。数据与逐批数值见weight_calibration.json/csv。BatchNorm只在标定副本变化；正式训练从相同原始初始化重新开始。

正式命令：`CUDA_VISIBLE_DEVICES=5 CUBLAS_WORKSPACE_CONFIG=:4096:8 /data4/czh/anaconda3/envs/yolo_dg/bin/python model_validation/source_snapshot/train_components.py --experiment C01_online_class_conditional --results_path model_validation`。启动前必须检查授权卡；当前环境相对results_path由入口解析到本目录。固定100轮seed11/batch12/640、最低源验证检测loss选EMA，原FAB/图像对抗不变。

`run_gpu.py`记录每次启动前卡/进程/所属用户检查。C01训练由原training_worker.py启动，接续控制器已交接为continuation_controller.py，实际训练进程保持；交接记录见model_validation/controller_handoff.json。各接续GPU子任务按autonomous_execution_policy.json重新检查0/1/4/5，仅用空闲卡。完成训练后自动标准七域评估、C01源训练特征/固定探针及verify_final.py；状态在model_validation/status.json，最终输出final_results.md和CSV。最终核验内通过condition_usage_audit/run_selected.py接续正式配对诊断，复用当前空闲卡检查，保存命令/PID/日志并运行report.py汇总。训练和控制器无需重启。第50轮与最终完成各一次事件通知，不读取中途模型做高频诊断。持续目标收到包含该诊断的完成事件后分析完整源证据，决定下一项机制；独立复现命令见该诊断实验计划。

断点续训沿用原入口`--resume`，额外保存/恢复共享条件判别器与其Adam状态。每次25/35/.../95轮刷新前后保存完整Student/检测EMA/判别器/优化器/RNG/目标、固定S0及源特征；刷新后的首个实际batch另存GT、图像索引与两个尺度按原分组同前向重算的batch-hard索引，以及同一前向按新域分组的假设索引。额外快照不参与未见域选权。

`fab_batch_audit/compare_records.py`在完整训练后的verify_final.py内自动汇总八次刷新后首batch的原/假设索引，按层、池类型和类别保存选择及域关系变化，不占GPU。全局簇编号交换等价性、逐类计数求和与配对变化检出检查见fab_batch_audit/implementation_verification.json。该记录不含hinge激活或逐triplet损失，不用于推断梯度冲突。

每次源验证检测loss刷新最优时同步保留`best_training_state.pt`，与所选检测EMA对应，包含当时Student、两个判别器、优化器、目标与随机状态，供后续机制分析。
