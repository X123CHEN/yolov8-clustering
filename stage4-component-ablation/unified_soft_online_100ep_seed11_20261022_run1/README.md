# 统一入口 Soft / Online 2×2 消融

唯一训练入口：source_snapshot/train_components.py；组件配置：source_snapshot/component_config.py。
GPU4：B_soft_fixed训练与评估完成后运行A_hard_fixed；GPU5：C_hard_online训练与评估完成后运行D_soft_online。
每张卡一个screen；任一组失败，该卡后续组停止，保留失败日志。
所有组从同一基座权重初始化，seed11、100轮、batch12、workers8、Unique源训练12742张、验证1592张。
沿用S4确定性后端、初始化、增强、FAB固定硬标签分组、对抗权重与GRL日程。

Soft只将对抗硬标签改为距离softmax概率，温度为S0源训练距离差中位数的0.5倍且固定。
Online在完成10、15、…、95轮后使用当前非EMA Student提取全源训练集无增强feat1均值/标准差，
固定S0 scaler、K=2 K-means重拟合、按新旧标签重叠对齐簇编号，并更新硬/软目标缓存。
无Teacher EMA、中心EMA、动态温度或FAB重新分组。训练验证与测试数据均不参与聚类。

以最低源验证检测loss选检测EMA，训练完成自动执行标准七域9433张测试。
主指标未见四域VOC AP50，同时报告七域/源三域、逐域、COCO及B−A、C−A、D−B、D−C、D−A与交互项。
status.json每30秒更新；每组training.log/testing.log、domain_cache/refresh_metrics.jsonl、epoch_audit.jsonl记录过程。
verification.json记录Hard/Soft历史一致性、刷新/恢复、开关及标准评估检查。本批为单seed消融。
