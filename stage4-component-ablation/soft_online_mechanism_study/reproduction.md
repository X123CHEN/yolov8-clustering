# 运行与复现

工作目录为本目录。统计环境为项目`stage0-latent_domain_analysis/.venv/bin/python`；GPU环境为`/data4/czh/anaconda3/envs/yolo_dg/bin/python`。当前训练环境PyTorch2.1.1+cu121、NumPy1.26.4；统计环境scikit-learn1.5.2、SciPy1.15.3。完整依赖见首批训练目录的`environment.txt`与`clustering_environment.txt`。

```bash
../../stage0-latent_domain_analysis/.venv/bin/python diagnostics/cache_diagnostics.py
../../stage0-latent_domain_analysis/.venv/bin/python diagnostics/temperature_counterfactual.py
CUDA_VISIBLE_DEVICES=0 /data4/czh/anaconda3/envs/yolo_dg/bin/python diagnostics/extract_features.py --experiment T02
CUDA_VISIBLE_DEVICES=0 /data4/czh/anaconda3/envs/yolo_dg/bin/python diagnostics/probe_gradients.py --experiment T02
../../stage0-latent_domain_analysis/.venv/bin/python diagnostics/compare_representations.py --experiment T02
../../stage0-latent_domain_analysis/.venv/bin/python diagnostics/render_diagnostics.py
/data4/czh/anaconda3/envs/yolo_dg/bin/python diagnostics/verify_round01_epoch050.py
```

T19、T29、T30同样执行提取、梯度诊断和表示对照；四卡分配见`feature_jobs.json`及`comparison_jobs.json`。先确认卡空闲再运行GPU命令。渲染需要四组梯度结果齐全。

提取按各实验原始image_index顺序，RGB直接BICUBIC缩放640，均值/样本标准差，batch12、workers4。保存best/last检测EMA来源、轮次、路径和维度。梯度诊断使用第100轮Student与匹配判别器，seed11、64个batch、每batch12图像、原训练数据预处理，模型train模式，无优化器更新，不保存任何修改后的权重。

K-means保持K2、n_init10、seed2；稳定性复核seed11和23。对角GMM为K2、n_init3、seed2、max_iter300、reg_covar1e-6、tol1e-3，同样复核seed11/23。这些种子用于离线初始化稳定性，不是检测模型跨seed实验。C1比较两种特征时分别在同一源训练集拟合通道标准化；C2比较K-means/GMM时固定S0及feat1。

所有路径来源见`experiment_paths.json`、`experiment_inventory.md`及各产物元数据。缓存JS采用自然对数；类别为图像级出现统计。温度反事实每个时点使用该时点真实距离和前一真实软目标，不递归假设训练轨迹。

正式训练的四条完整启动命令与环境在`round01_fixed_temperature_100ep_seed11_20261104/launch_logs/M*.sh`，每组自动执行100轮训练及七域评估。不要重复运行正在执行的启动脚本。源码快照中的训练入口与既有基线一致，各组只改变temperature_mode；配置差异与字节级源码一致性记录在`verification.json`，实际运行配置在各实验`run_config.json`。

## 首批完成核验

四组100轮、统一选权、七域评估和缓存公式的独立核验：`diagnostics/verify_m01_final.py`、`verify_m02_final.py`、`verify_m03_final.py`、`verify_m04_final.py`。汇总直接对照和T02、完整目标与梯度轨迹：

```bash
/data4/czh/anaconda3/envs/yolo_dg/bin/python diagnostics/finalize_round01.py
```

输出保存在`round01_fixed_temperature_100ep_seed11_20261104/checks/final/`。已有结果无需重复评估。

## 后续单项机制

M05/M07均使用`round02_center_ema_100ep_seed11_20261105/source_snapshot`中的中心更新实现；M07冻结副本的训练、聚类、评估算法代码逐字一致，仅实验配置与报告入口不同。M06复用首批原算法，仅聚类特征配置改为EMA。每批`launch.py`包含进程/用户/显存检查，`verification.json`保存启动前检查，`launch_verification.json`保存实际配置、初始目标与首批梯度核验。运行中的任务不重复启动。

M05：`round02_center_ema_100ep_seed11_20261105`，中心率0.5/目标率1；M06：`round03_ema_full_target_100ep_seed11_20261105`，EMA特征/目标率1；M07：`round05_center_target050_100ep_seed11_20261105`，中心率0.5/目标率0.5。三组均100轮seed11、既定选权与自动七域评估。

标准化离线诊断位于`round04_scaler_diagnosis_20261105`：`extract_features.py`保留best/last检测EMA原始源训练特征，`compare_scalers.py`在同一feat1上以固定T0对比S0和当前源训练重新标准化。结果与来源metadata均保存，完成的提取不重跑。

## 同模型温度目标梯度

`round06_paired_gradient_diagnosis_20261105/probe.py`按M01/M04各64个源训练batch，在共享前向上计算两种目标的三层梯度；目标由实际95轮距离和85轮旧目标构造，均保留既定混合率。状态、日志、目标数组、采样路径、checkpoint来源和梯度CSV均保留本批目录，`worker.py`检查空闲授权卡并在完成后自动汇总。`summarize.py`生成结果表；无优化器更新，原训练及检测选权协议不变。

配对梯度产物核验使用`round06_paired_gradient_diagnosis_20261105/verify_results.py`：从保存距离与旧目标精确重算两臂目标，检查64批×3层CSV、范数/余弦恒等式及汇总；不重跑GPU探针。核验已通过。

M06前50轮检查：`/data4/czh/anaconda3/envs/yolo_dg/bin/python diagnostics/verify_m06_epoch050.py`，仅使用实际配置、保存缓存、源码调用路径及已有梯度；输出在`round03_ema_full_target_100ep_seed11_20261105/checks/epoch050/`。留存原K-means输出只能核验当时可用的最新刷新，历史EMA来源不通过缺失快照重建。

M05前50轮核验：`diagnostics/verify_m05_epoch050.py`，仅复用实际缓存、原拟合中心、配置/源码与已有梯度，精确检查中心0.5公式及目标完整替换；输出在`round02_center_ema_100ep_seed11_20261105/checks/epoch050/`。

M07前50轮核验：`diagnostics/verify_m07_epoch050.py`，复用保存的拟合中心、缓存、配置及既有梯度；分别精确重算中心与软目标0.5公式，记录硬标签、软目标argmax和二者不一致比例；输出位于`round05_center_target050_100ep_seed11_20261105/checks/epoch050/`。

## 三类最佳模型TTA完整评估

批次`tta_best3_multiscale_flip_20261105`已完成T02/T25/T19各9433张六视图推理。`source_snapshot/new_experiments/component_ablation/tta_inference.py`实现512/640/768、水平翻转逆变换和统一按类NMS，`verification.json`记录三模型×七域的640单视图与历史预测精确复现。`verify_final.py`读取完成标记、权重来源、七域图像ID、原协议、域指标及各集合均值，最终核验通过；不重跑GPU评估。`report.py`从保存CSV生成完整结果；原始预测和VOC/COCO指标保留在各模型`results/*/testing/`，原无TTA结果保留原目录。

M06完整核验与分析：`diagnostics/verify_m06_final.py`核验100轮、选权、全部缓存公式及标准七域协议；`diagnostics/analyze_m06_final.py`验证实际EMA配置/源码调用和第95轮全量拟合，生成与M04、M02的完整刷新、梯度、检测指标及差值。输出：`round03_ema_full_target_100ep_seed11_20261105/checks/M06_final/`，不重复GPU训练或评估。

M05完整核验和分析：`diagnostics/verify_m05_final.py`核验100轮、选权、固定温度/目标及标准七域协议；`diagnostics/analyze_m05_final.py`逐一验证八次中心0.5公式、第95轮原拟合编号对齐与实际距离，汇总对M04的完整刷新、梯度和检测指标。输出在`round02_center_ema_100ep_seed11_20261105/checks/M05_final/`，没有重跑GPU评估。

M07完整核验与分析：`diagnostics/verify_m07_final.py`精确检查八次0.5目标混合、100轮选权及七域协议，`diagnostics/analyze_m07_final.py`检查八次中心公式、95轮原拟合与距离，并汇总M01对照。阶段整理：`diagnostics/summarize_mechanism_stage.py`读取已核验产物，生成`阶段汇总.csv`和`机制阶段总结.md`，包括全部代码、权重、配置和核验路径，不重跑GPU任务。

样本贡献汇总：`/data4/czh/anaconda3/envs/yolo_dg/bin/python diagnostics/summarize_sample_contributions.py`。复用T02/T19/T29/T30既有第100轮64批探针，核对样本目标与最终缓存，按硬簇、全源熵75%分位和距离95%分位汇总至`results/gradient_probes/contribution_summary.csv`；无需加载模型或使用GPU。logit残差范数不是骨干梯度范数；交叉熵占比不直接代表监督错误率。
