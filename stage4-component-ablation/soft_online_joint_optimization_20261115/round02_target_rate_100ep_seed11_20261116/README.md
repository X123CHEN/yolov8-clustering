# 第二批：软中心目标更新幅度

当前目标为标准单视图七域等权VOC AP50≥41.5%。四组均从原基础权重完整训练100轮，源验证最低检测loss选择检测EMA后自动标准七域评估。

|实验|GPU|直接对照|特征来源|目标率|
|---|---:|---|---|---:|
|J05|4|J02|Student|0.25|
|J06|5|J02|Student|0.75|
|J07|6|J04|检测EMA|0.25|
|J08|7|J04|检测EMA|0.75|

每组相对直接对照仅改变online_target_update_rate。完整计划见[实验计划](实验计划.md)，实际配置见configs，运行状态见status.json，启动命令及进程见launch_manifest.json。聚类与训练实现沿用首批源码，配置差异见config_changes.patch。

启动检查见[verification.json](verification.json)。50轮及100轮评估完成自动发一次节点通知；真实异常单独处理。普通自动续接不核查，不重复报告。

跨批进展见[实验总览](../实验总览.md)。
