# 类别选择域输出匹配对照

直接对照C02，固定设计见[实验计划](实验计划.md)。源码与差异独立冻结；worker.py顺序接续检查、100轮、标准七域、源探针和配对头复核。

启动：`/data4/czh/anaconda3/envs/yolo_dg/bin/python /data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_mechanism_study/round15_class_selected_readout_100ep_seed11_20261108/launch.py`。启动器先检查宿主进程/用户/显存与重复任务；后台依次执行零权重/非零三步检查，检查通过后才进入正式100轮，随后标准七域、源探针与配对头复核。CPU及GPU零/非零三步检查均通过，已于2026-11-08 04:35在GPU5启动正式100轮；控制器2465668，训练2466455。
