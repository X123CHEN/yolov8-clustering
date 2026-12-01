"""风格硬/软聚类对抗实验配置。

快速使用：
1. 主消融 E2/E3/E4/E5 只修改 ``STYLE_EXPERIMENT_NAME``。
2. 温度消融修改 ``STYLE_SOFT_TEMPERATURE``。
3. 实验 5 的置信度消融修改 ``STYLE_CONFIDENCE_FLOOR/POWER``。
4. 对抗强度消融修改 ``STYLE_ADV_LOSS_WEIGHT``。

每次启动训练都会按实验名和关键超参数建立独立日志目录，并保存本文件快照。
"""

from pathlib import Path


# 项目根目录。其余路径都基于该目录生成，通常不需要修改。
PROJECT_ROOT = Path(__file__).resolve().parent

# =============================================================================
# 1. 主实验选择：日常切换实验主要修改这一部分
# =============================================================================
# mode / topk / use_confidence 是绑定关系，请不要拆开单独修改：
#   style_hard          : E2，硬路由，每张图只进入原硬标签对应的一个分支
#   exp3_soft_dense     : E3，完整软路由，每张图进入三个分支
#   exp4_soft_top2      : E4，保留概率最大的两个分支并重新归一化
#   exp5_soft_top2_conf : E5，Top-2 路由再乘以基于完整概率熵的置信度
STYLE_EXPERIMENT_PRESETS = {
    "style_hard": {"mode": "hard", "topk": 1, "use_confidence": False},
    "exp3_soft_dense": {"mode": "soft_dense", "topk": 3, "use_confidence": False},
    "exp4_soft_top2": {"mode": "soft_top2", "topk": 2, "use_confidence": False},
    "exp5_soft_top2_conf": {
        "mode": "soft_top2_conf", "topk": 2, "use_confidence": True
    },
}

# 主消融实验只需修改这一行。当前默认先运行 E3。
# 可选值："style_hard" / "exp3_soft_dense" /
#         "exp4_soft_top2" / "exp5_soft_top2_conf"
STYLE_EXPERIMENT_NAME = "style_hard"

# 是否启用风格对抗组件。当前训练入口按启用状态设计，正式实验保持 True。
STYLE_ADV_ENABLED = True

# 风格域数量由原 K-means 和三个专家共同决定，必须保持为 3。
NUM_STYLE_DOMAINS = 3

# Style_k 必须与第 k 个聚类中心和第 k 个判别器严格对应，禁止调换顺序。
STYLE_EXPERT_PATHS = [
    str(PROJECT_ROOT / "results" / "Pre_train" / f"Style_{k}" / "best_epoch_weights.pth")
    for k in range(NUM_STYLE_DOMAINS)
]

# 风格聚类与对抗统一使用浅层 feat1：输入 640 时为 80×80、128 通道。
# 这样路由依据和被对齐的风格表征处于同一层，正式实验保持该值不变。
STYLE_FEATURE_LAYER = "feat1_80x80"

# 三个专家只作为固定参考，不参与梯度更新；以下三项正式实验不要关闭。
FREEZE_STYLE_EXPERTS = True
STYLE_EXPERT_EVAL_MODE = True
STYLE_EXPERT_NO_GRAD = True

# =============================================================================
# 2. 离线聚类缓存：已生成并验证，通常不需要修改
# =============================================================================
STYLE_TRAIN_CACHE = str(PROJECT_ROOT / "style_cache" / "train_style_distances.npz")
STYLE_VAL_CACHE = str(PROJECT_ROOT / "style_cache" / "val_style_distances.npz")
# 可移植的 scaler mean/scale 和 K-means centers，不依赖原 pickle 类定义。
STYLE_CLUSTER_PARAMS = str(PROJECT_ROOT / "style_cache" / "cluster_params.npz")
STYLE_CLUSTER_METADATA = str(PROJECT_ROOT / "style_cache" / "cluster_metadata.json")

# 训练时强制检查 argmax(q) 与原硬标签一致；正式实验必须保持 True 和 0.0。
ASSERT_HARD_LABEL_MATCH = True
HARD_LABEL_MATCH_TOLERANCE = 0.0

# =============================================================================
# 3. 软路由参数：温度是 E3/E4/E5 的首要调参项
# =============================================================================
# 温度 tau：越小越接近硬路由，越大越平均。
# 初步建议先用 1.0 完成主消融，再测试 0.5 / 1.0 / 2.0。
STYLE_SOFT_TEMPERATURE = 1.0

# 数值稳定项，不属于消融参数，不建议修改。
STYLE_SOFT_EPS = 1e-8

# =============================================================================
# 4. 聚类置信度参数：只对 E5 soft_top2_conf 生效
# =============================================================================
# entropy：使用完整三个软概率的归一化熵计算置信度。  
# czh补充：
# 最大概率置信度max_prob，没有完整利用第二、第三个分量的信息
# 概率间隔margin，使用第一大概率减第二大概率，强调主风格与次风格之间的差距
# 当前默认最优是entropy，其它两个可选
STYLE_CONFIDENCE_TYPE = "entropy"

# 置信度下限：0 表示不保护低置信样本，值越大则降权越温和。
# 初步主实验使用 0.2，后续建议测试 0.0 / 0.1 / 0.2 / 0.5。
STYLE_CONFIDENCE_FLOOR = 0.2

# 置信度幂次 gamma：>1 加强降权，更强调典型风格样本；更强地抑制模糊样本；可能过度忽略难样本。
# <1 减弱降权；减弱不同样本之间的置信度差异；边界样本保留更多影响；实验 5 会更接近实验 4。
# 第一轮固定 1.0。
STYLE_CONFIDENCE_POWER = 1.0

# 必须保持 True：先用完整 q 算熵，再执行 Top-2，避免虚高置信度。
CONFIDENCE_FROM_FULL_PROB = True

# =============================================================================
# 5. 路由执行与对抗损失参数
# =============================================================================
# 第一版三个专家均对完整 batch 前向。真正子 batch 稀疏加速尚未实现，保持 False。
STYLE_SPARSE_EXPERT_FORWARD = False

# 小于该值的路由权重截断功能当前未启用；0.0 表示不额外截断。
STYLE_MIN_ROUTING_WEIGHT = 0.0

# Student 对抗损失系数 lambda_adv。0.7 来自现有硬聚类实验 args.W_gen，
# 主路由消融阶段固定 0.7；确定最佳路由后可测试 0.3 / 0.5 / 0.7 / 1.0。
STYLE_ADV_LOSS_WEIGHT = 0.7

# 为复现并公平比较原硬实验，第一轮关闭 warmup。
# 如果后续观察到训练初期明显震荡，可单独做开关消融并设置 5 或 10 个 epoch。
STYLE_ADV_WARMUP_ENABLED = False
STYLE_ADV_WARMUP_EPOCHS = 10

# 路由概率和置信度来自离线聚类，必须与模型计算图分离。
DETACH_ROUTING_WEIGHT = True
DETACH_CONFIDENCE_WEIGHT = True

# =============================================================================
# 6. 日志选项：建议全部保持开启
# =============================================================================
LOG_STYLE_BRANCH_LOSS = True
LOG_STYLE_BRANCH_MASS = True
LOG_STYLE_PROBABILITY_STATS = True
LOG_STYLE_CONFIDENCE_STATS = True
SAVE_STYLE_ROUTING_SNAPSHOT = True


# =============================================================================
# 7. 初步消融实验计划（仅作为运行清单，不会自动覆盖上面的配置）
# =============================================================================
# 推荐按 stage 顺序执行；同一 stage 除列出的变量外，其余训练条件保持一致。
# 每个字典就是一次建议运行，可据此手动修改上面的 4 个核心变量。
INITIAL_ABLATION_PLAN = (
    # Stage A：首先确认软路由/稀疏路由/置信度本身是否有效。
    {"run": "E2_hard", "stage": "A_main", "experiment": "style_hard",
     "temperature": 1.0, "confidence_floor": 0.2, "adv_weight": 0.7},
    {"run": "E3_dense_tau1", "stage": "A_main", "experiment": "exp3_soft_dense",
     "temperature": 1.0, "confidence_floor": 0.2, "adv_weight": 0.7},
    {"run": "E4_top2_tau1", "stage": "A_main", "experiment": "exp4_soft_top2",
     "temperature": 1.0, "confidence_floor": 0.2, "adv_weight": 0.7},
    {"run": "E5_top2_conf_tau1_floor02", "stage": "A_main",
     "experiment": "exp5_soft_top2_conf", "temperature": 1.0,
     "confidence_floor": 0.2, "adv_weight": 0.7},

    # Stage B：在 Stage A 的最佳软路由模式上扫描温度。
    {"run": "tau_0.5", "stage": "B_temperature", "experiment": "BEST_SOFT_MODE",
     "temperature": 0.5, "confidence_floor": 0.2, "adv_weight": 0.7},
    {"run": "tau_1.0", "stage": "B_temperature", "experiment": "BEST_SOFT_MODE",
     "temperature": 1.0, "confidence_floor": 0.2, "adv_weight": 0.7},
    {"run": "tau_2.0", "stage": "B_temperature", "experiment": "BEST_SOFT_MODE",
     "temperature": 2.0, "confidence_floor": 0.2, "adv_weight": 0.7},

    # Stage C：仅对 E5，在最佳温度下扫描置信度下限。
    {"run": "floor_0.0", "stage": "C_confidence", "experiment": "exp5_soft_top2_conf",
     "temperature": "BEST_TAU", "confidence_floor": 0.0, "adv_weight": 0.7},
    {"run": "floor_0.1", "stage": "C_confidence", "experiment": "exp5_soft_top2_conf",
     "temperature": "BEST_TAU", "confidence_floor": 0.1, "adv_weight": 0.7},
    {"run": "floor_0.2", "stage": "C_confidence", "experiment": "exp5_soft_top2_conf",
     "temperature": "BEST_TAU", "confidence_floor": 0.2, "adv_weight": 0.7},
    {"run": "floor_0.5", "stage": "C_confidence", "experiment": "exp5_soft_top2_conf",
     "temperature": "BEST_TAU", "confidence_floor": 0.5, "adv_weight": 0.7},

    # Stage D：固定最佳路由、温度和置信度，再调整对抗损失强度。
    {"run": "adv_0.3", "stage": "D_adv_weight", "experiment": "BEST_MODE",
     "temperature": "BEST_TAU", "confidence_floor": "BEST_FLOOR", "adv_weight": 0.3},
    {"run": "adv_0.5", "stage": "D_adv_weight", "experiment": "BEST_MODE",
     "temperature": "BEST_TAU", "confidence_floor": "BEST_FLOOR", "adv_weight": 0.5},
    {"run": "adv_0.7", "stage": "D_adv_weight", "experiment": "BEST_MODE",
     "temperature": "BEST_TAU", "confidence_floor": "BEST_FLOOR", "adv_weight": 0.7},
    {"run": "adv_1.0", "stage": "D_adv_weight", "experiment": "BEST_MODE",
     "temperature": "BEST_TAU", "confidence_floor": "BEST_FLOOR", "adv_weight": 1.0},
)


def resolve_style_experiment_config():
    """解析当前实验预设，并返回训练循环实际使用的配置。"""
    if STYLE_EXPERIMENT_NAME not in STYLE_EXPERIMENT_PRESETS:
        raise ValueError(f"Unknown STYLE_EXPERIMENT_NAME: {STYLE_EXPERIMENT_NAME}")
    preset = STYLE_EXPERIMENT_PRESETS[STYLE_EXPERIMENT_NAME]
    cfg = {
        "experiment_name": STYLE_EXPERIMENT_NAME,
        "mode": preset["mode"],
        "topk": preset["topk"],
        "use_confidence": preset["use_confidence"],
        "temperature": STYLE_SOFT_TEMPERATURE,
        "confidence_type": STYLE_CONFIDENCE_TYPE,
        "confidence_floor": STYLE_CONFIDENCE_FLOOR,
        "confidence_power": STYLE_CONFIDENCE_POWER,
        "adv_weight": STYLE_ADV_LOSS_WEIGHT,
        "sparse_expert_forward": STYLE_SPARSE_EXPERT_FORWARD,
        "eps": STYLE_SOFT_EPS,
    }
    validate_style_config(cfg)
    return cfg


def validate_style_config(cfg):
    """训练启动前检查非法组合，防止不同消融设置被意外混用。"""
    valid_modes = {"hard", "soft_dense", "soft_top2", "soft_top2_conf"}
    if cfg["mode"] not in valid_modes:
        raise ValueError(f"Invalid style mode: {cfg['mode']}")
    if NUM_STYLE_DOMAINS != 3:
        raise ValueError("This implementation requires NUM_STYLE_DOMAINS == 3")
    if cfg["temperature"] <= 0:
        raise ValueError("STYLE_SOFT_TEMPERATURE must be > 0")
    if not 0.0 <= cfg["confidence_floor"] <= 1.0:
        raise ValueError("STYLE_CONFIDENCE_FLOOR must be in [0, 1]")
    if cfg["confidence_power"] <= 0:
        raise ValueError("STYLE_CONFIDENCE_POWER must be > 0")
    expected = {
        "hard": (1, False),
        "soft_dense": (3, False),
        "soft_top2": (2, False),
        "soft_top2_conf": (2, True),
    }[cfg["mode"]]
    if (cfg["topk"], cfg["use_confidence"]) != expected:
        raise ValueError(f"Illegal preset for mode {cfg['mode']}")
    if cfg["sparse_expert_forward"]:
        raise ValueError("Sparse expert forward is not implemented in the correctness-first version")
