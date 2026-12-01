# 任务3：真实源国留一验证

依据上一级next_mechanism_decision.md进入限定6组研究。实验计划.md、locked_plan.json、job_manifest.json定义固定对象；status.json、controller.json和launches记录实际进程。旧12组只读，不重复训练。

同折两方法共享project/stage0-latent_domain_analysis下新拟合的S0/中心/初始目标。folds/<留出国>/artifacts_complete.json记录源排除与初始化缓存来源；country_cluster.csv、initial_semantics.json、cluster_representatives.jpg给出初始语义。训练与七域测试保存在folds/<留出国>/runs/<实验名>，逐轮完整状态保存在epochs/。

后台入口：`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /data4/czh/anaconda3/envs/yolo_dg/bin/python -u controller.py`。仅启动一个控制器，启动前核验controller.json PID；已有任务运行时不重启总控制器。

CPU初始化：`/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage0-latent_domain_analysis/.venv/bin/python prepare_folds.py`。原始冻结逐图风格缓存仅按训练国家索引复用，初始化S0、K=2中心与初始目标在每折独立重拟合；留出数据不参与拟合。

模型仅50轮、每组最终评估完成、阶段完成或真实故障分析，不做等待轮询。50轮使用`audit_milestone.py --fold <国家> --method Fixed/Online`只读核验；其余保持完整100轮。A为主协议，B为实际成熟事件/时间匹配诊断；测试指标不用于任何训练参数或选择规则。每次GPU子进程启动前重新核验0/1/4/5进程、用户、显存、利用率，不抢占，不删除任何权重。

最终状态：[三折结果](leave_one_source_domain_out.md)、[接续条件决策](task4_gate_decision.md)。六组已完成，600份状态保留，配对多seed条件未满足，无待启动作业。
