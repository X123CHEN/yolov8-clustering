# FAB / SupCon 消融

实验总览见 [实验总览.md](实验总览.md)。

共享内容对齐实现：`../new_experiments/component_ablation/alignment.py`。
共享开关：`../train_components.py --experiment <预设> --align_type none|triplet|supcon --supcon_temp 0.07`。

S01使用round01目录中的J02冻结代码及SupCon预设；运行配置、日志、权重、测试结果均存入该目录。
启动：在round01目录使用yolo_dg环境执行 `python controller.py`。
控制器已启动时不要重复执行；可直接读取status.json了解状态。
