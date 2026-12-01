# 留出India / Fixed第50轮核验

第1—50轮完整状态独立保留；第50轮完整状态、42350个模型/EMA优化步及源loss一致。

训练10164张、内部源验证1270张，仅Japan和United_States，实际缓存与源标签覆盖一致，训练/验证无交集且India排除。前50轮无中心或目标刷新，FAB初始分组保持。

第50轮内部源loss=4.524253968；前50轮最低在25轮，loss=4.416048413。

与同折Online首轮刷新前1—25轮源指标最大差：{'train_loss': 0.0, 'val_loss': 0.0, 'map_50': 0.0, 'loss_yolo': 0.0, 'loss_triplet': 0.0, 'loss_generator': 0.0}。

Fixed不具备Online成熟资格，B按同折Online实际事件使用55—100轮匹配窗口。保持原100轮训练，完成后内部源loss锁定A/B/100，再测试；不读取留出或原四未见AP作训练决策。
