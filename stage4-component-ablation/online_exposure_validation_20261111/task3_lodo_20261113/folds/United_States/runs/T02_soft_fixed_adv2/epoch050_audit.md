# 留出United States / Fixed第50轮核验

第1—50轮完整状态独立保留；第50轮完整状态、37100个模型/EMA优化步及源loss一致。

训练8898张、内部源验证1112张，仅India和Japan，实际缓存与源标签覆盖一致，训练/验证无交集且United States排除。前50轮无中心或目标刷新，FAB初始分组保持。

第50轮内部源loss=5.162360521；前50轮最低在29轮，loss=5.013108546。

与同折Online首轮刷新前1—25轮源指标最大差：{'train_loss': 0.0, 'val_loss': 0.0, 'map_50': 0.0, 'loss_yolo': 0.0, 'loss_triplet': 0.0, 'loss_generator': 0.0}。

Fixed不具备Online成熟资格。B按同折Online实际事件使用55—100轮匹配窗口。保持原100轮训练，完成后内部源loss锁定A/B/100，再测试；不读取留出或原四未见AP作训练决策。
