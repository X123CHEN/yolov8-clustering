"""Shared S4 protocol, independent components, and experiment schedules."""
from copy import deepcopy


DEFAULT_EXPERIMENT = '03_latent_kway_hard'

COMMON = {
    'epochs': 100,
    'seed': 11,
    'batch_size': 12,
    'num_workers': 8,
    'nominal_lr': 0.01,
    'min_lr_ratio': 0.01,
    'momentum': 0.937,
    'weight_decay': 5e-4,
    'critic_lr': 1e-5,
    'critic_betas': [0.9, 0.999],
    'gradient_clip': 2.0,
    'detection_weight': 1.0,
    'fab_weight': 0.3,
    'soft_assignment': False,
    'online_clustering': False,
    'temperature_multiplier': 0.5,
    'temperature_mode': 'fixed',
    'gradient_probe_steps': [0],
    'online_warmup_epochs': 10,
    'online_refresh_interval': 5,
    'online_target_update_rate': 1.0,
    'online_feature_model': 'student',
}

# FAB always uses the original domain labels; Soft/Online affect only the K-way targets.
EXPERIMENTS = {
    '00_detector_only': {
        'title': '纯检测', 'gpu': 0, 'domain_partition': 'latent',
        'adversary': 'none', 'fab': False, 'adversarial_weight': 0.0,
    },
    '01_country_multi_unique': {
        'title': '国家域多专家', 'gpu': 1, 'domain_partition': 'country',
        'adversary': 'multi_expert', 'fab': True, 'adversarial_weight': 0.7,
    },
    '02_latent_multi_unique': {
        'title': '潜在域多专家', 'gpu': 2, 'domain_partition': 'latent',
        'adversary': 'multi_expert', 'fab': True, 'adversarial_weight': 0.7,
    },
    '03_latent_kway_hard': {
        'title': '潜在域Hard K-way', 'gpu': 3, 'domain_partition': 'latent',
        'adversary': 'kway', 'fab': True,
        'adversarial_weight': 0.014579329162945357,
    },
}

for name, title, gpu, soft, online in (
    ('A_hard_fixed', 'Hard Fixed', 4, False, False),
    ('B_soft_fixed', 'Soft Fixed', 4, True, False),
    ('C_hard_online', 'Hard Online', 5, False, True),
    ('D_soft_online', 'Soft Online', 5, True, True),
):
    EXPERIMENTS[name] = dict(title=title, gpu=gpu, domain_partition='latent',
        adversary='kway', fab=True, adversarial_weight=0.014579329162945357,
        soft_assignment=soft, online_clustering=online)

for name, base, title, gpu, change, hypothesis, overrides in (
    ('T01_soft_fixed_tau025', 'B_soft_fixed', 'Soft Fixed 温度0.25', 4,
     'temperature_multiplier: 0.5 -> 0.25',
     '较低温度保留软边界并增强域目标区分度，检验软化程度是否影响检测收益。',
     {'temperature_multiplier': 0.25}),
    ('T02_soft_fixed_adv2', 'B_soft_fixed', 'Soft Fixed 对抗权重2倍', 5,
     'adversarial_weight: 0.014579329162945357 -> 0.029158658325890714',
     '保持软归属不变，检验增加域损失权重是否改善当前较弱的对抗影响；有效时补Hard同权重对照。',
     {'adversarial_weight': 0.029158658325890714}),
    ('T03_hard_online_interval10', 'C_hard_online', 'Hard Online 间隔10轮', 4,
     'online_refresh_interval: 5 -> 10',
     '保留第10轮首次刷新，降低目标切换频率，检验源域损失与在线更新频率的关系。',
     {'online_refresh_interval': 10}),
    ('T04_soft_online_dynamic_tau', 'D_soft_online', 'Soft Online 动态温度', 5,
     'temperature_mode: fixed -> source_margin',
     '每次刷新后固定距离差中位数与温度的比例为2，检验特征尺度变化引起的软目标变尖是否影响收益。',
     {'temperature_mode': 'source_margin'}),
    ('T05_hard_fixed_adv2', 'A_hard_fixed', 'Hard Fixed 对抗权重2倍对照', 4,
     'adversarial_weight: 0.014579329162945357 -> 0.029158658325890714',
     'T02七域40.958326%，较原Soft Fixed提高1.054073个百分点；补同权重Hard Fixed，分离共同权重调整与软标签的贡献。',
     {'adversarial_weight': 0.029158658325890714}),
    ('T06_soft_fixed_adv3', 'B_soft_fixed', 'Soft Fixed 对抗权重3倍', 5,
     'adversarial_weight: 0.014579329162945357 -> 0.043737987488836075（相对T02再乘1.5）',
     'T02同时改善源域与未见域，七域距41%差0.041674个百分点；保持温度0.5，检验相邻的3倍强度，不假设AP随权重单调。',
     {'adversarial_weight': 3 * 0.014579329162945357}),
    ('T07_soft_fixed_adv15', 'B_soft_fixed', 'Soft Fixed 对抗权重1.5倍', 4,
     'adversarial_weight: 基准权重×1.5，temperature_multiplier保持0.5',
     '同权重2倍时Soft比Hard高0.772813个百分点；3倍较2倍七域下降0.408503个百分点。向2倍以下检验1.5倍，寻找更合适的源域与未见域平衡。',
     {'adversarial_weight': 1.5 * 0.014579329162945357}),
    ('T08_soft_fixed_adv25', 'B_soft_fixed', 'Soft Fixed 对抗权重2.5倍', 5,
     'adversarial_weight: 基准权重×2.5，temperature_multiplier保持0.5',
     '2倍七域40.958326%，3倍40.549824%；3倍未见域略升但源域明显下降。检验二者之间的2.5倍，不继续向更强权重外推。',
     {'adversarial_weight': 2.5 * 0.014579329162945357}),
    ('T09_soft_fixed_adv2_tau0625', 'B_soft_fixed', 'Soft Fixed 权重2倍温度0.625', 4,
     '相对T02仅temperature_multiplier: 0.5 -> 0.625；adversarial_weight保持2倍',
     '1、1.5、2、2.5、3倍强度中2倍七域最高；较低温度0.25未改善。保留2倍权重，检验适度平缓的软目标是否改善源域与未见域平衡。',
     {'adversarial_weight': 2 * 0.014579329162945357, 'temperature_multiplier': 0.625}),
    ('T10_soft_online_adv2', 'D_soft_online', 'Soft Online 对抗权重2倍', 5,
     '相对原D仅adversarial_weight: 基准1倍 -> 2倍；温度0.5、刷新间隔5轮保持原设置',
     '2倍权重下Soft Fixed比同权重Hard Fixed高0.772813个百分点。检验这一强度与原在线更新的交互；与T02比较隔离Online增量。',
     {'adversarial_weight': 2 * 0.014579329162945357}),
    ('T11_soft_online_adv2_warm20', 'D_soft_online', 'Soft Online 权重2倍首次更新20轮', 2,
     '相对T10仅首次重聚类: 完成10轮 -> 完成20轮；权重2倍、温度系数0.5、间隔5轮',
     'T10首次更新后软标签变尖，七域较T02低1.263968个百分点；推迟首次更新至源验证损失下降趋缓的20轮，检验早期目标切换的影响。',
     {'adversarial_weight': 2 * 0.014579329162945357, 'online_warmup_epochs': 20}),
    ('T12_soft_online_adv2_warm20_interval10', 'D_soft_online', 'Soft Online 权重2倍首次更新20轮间隔10轮', 3,
     '相对T11仅刷新间隔: 5 -> 10轮；首次更新20轮、权重2倍、温度系数0.5',
     '与T11配对检验延后首次更新后减少目标切换频率的作用；既有T03是Hard且权重1倍，不能替代当前Soft权重2倍的对照。',
     {'adversarial_weight': 2 * 0.014579329162945357,
      'online_warmup_epochs': 20, 'online_refresh_interval': 10}),
):
    EXPERIMENTS[name] = dict(EXPERIMENTS[base], title=title, gpu=gpu,
        reference_experiment=base, change_summary=change, hypothesis=hypothesis,
        gradient_probe_steps=[0, 265, 531, 796], primary_metric='all7_voc_map50', **overrides)

for name, title, gpu, change, hypothesis, overrides in (
    ('T13_soft_online_adv2_warm20_interval10_dynamic_tau', 'Soft Online 日程20/10动态温度', 2,
     '相对T12仅temperature_mode: fixed -> source_margin；每次刷新T=0.5×当前源训练距离差中位数',
     'T12仍低于T02；首次刷新中约79%的软标签L1变化来自未换域图片。检验特征尺度变化后的归属变尖是否限制在线收益。',
     {'temperature_mode': 'source_margin'}),
    ('T14_soft_online_adv2_warm20_interval10_target025', 'Soft Online 日程20/10软目标更新率0.25', 3,
     '相对T12仅online_target_update_rate: 1 -> 0.25；q更新为0.75×旧目标+0.25×当前距离软归属',
     'T12首次软目标L1跳变0.209277；更新率0.25将单次跳变约束为原来的四分之一，接近后续普通刷新幅度，检验逐步更新目标的效果。',
     {'online_target_update_rate': 0.25}),
):
    EXPERIMENTS[name] = dict(EXPERIMENTS['T12_soft_online_adv2_warm20_interval10'], title=title, gpu=gpu,
        change_summary=change, hypothesis=hypothesis, **overrides)

for name, title, gpu, change, hypothesis, overrides in (
    ('T15_soft_online_dynamic_warm25', 'Soft Online 动态温度首次更新25轮', 2,
     '相对T13仅首次重聚类: 完成20轮 -> 完成25轮；动态温度、间隔10轮、完整软目标替换',
     'T13选权28轮、T02选权29轮且源域仍有差距；推迟5轮，检验在选权窗口前减少固定初始分域的扰动，同时保留实际在线更新。',
     {'online_warmup_epochs': 25}),
    ('T16_soft_online_dynamic_ema', 'Soft Online 动态温度使用检测EMA特征', 3,
     '相对T13仅online_feature_model: student -> ema；使用现有检测EMA提取全源聚类特征',
     '软目标平滑未改善七域；改在特征提取模型层使用已有权重EMA，检验表示随训练变化的平滑，而非延迟混合聚类软目标。',
     {'online_feature_model': 'ema'}),
):
    EXPERIMENTS[name] = dict(EXPERIMENTS['T13_soft_online_adv2_warm20_interval10_dynamic_tau'],
        title=title, gpu=gpu, change_summary=change, hypothesis=hypothesis, **overrides)

for name, title, gpu, change, hypothesis, overrides in (
    ('T17_soft_online_dynamic_ema_warm25', 'Soft Online 动态温度EMA首次更新25轮', 2,
     '相对T16仅首次重聚类: 完成20轮 -> 完成25轮；EMA特征、动态温度、间隔10轮',
     'T15延后更新和T16使用EMA分别较T13提高七域0.155610和0.046955个百分点；检验两者组合，相对T15只改变特征来源。',
     {'online_warmup_epochs': 25}),
    ('T18_soft_online_dynamic_ema_interval5', 'Soft Online 动态温度EMA刷新间隔5轮', 3,
     '相对T16仅刷新间隔: 10 -> 5轮；首次20轮、EMA特征和动态温度保持不变',
     'T16的30/40轮目标变化小于当前Student方案；缩短保持目标不变的间隔，检验EMA滞后之外的标签陈旧，并在25轮选权窗口前产生第二次刷新。',
     {'online_refresh_interval': 5}),
):
    EXPERIMENTS[name] = dict(EXPERIMENTS['T16_soft_online_dynamic_ema'], title=title, gpu=gpu,
        change_summary=change, hypothesis=hypothesis, **overrides)

for name, title, gpu, change, hypothesis, overrides in (
    ('T19_soft_online_dynamic_target050', 'Soft Online 动态温度目标更新率0.5', 0,
     '相对T15仅online_target_update_rate: 1 -> 0.5；25/10、Student及动态温度不变',
     'T15首次目标L1变化0.120153且仍低于Fixed；保留一半旧目标，检验首次分域扰动与适应速度的折中。',
     {'online_target_update_rate': 0.5}),
    ('T20_soft_online_dynamic_target075', 'Soft Online 动态温度目标更新率0.75', 1,
     '相对T15仅online_target_update_rate: 1 -> 0.75；25/10、Student及动态温度不变',
     '与T19检验更轻的目标平滑；保留四分之一旧目标，降低对已过时分域的依赖，同时减小首次跳变。',
     {'online_target_update_rate': 0.75}),
    ('T21_soft_online_dynamic_adv15', 'Soft Online 动态温度对抗权重1.5倍', 2,
     '相对T15仅adversarial_weight: 基准2倍 -> 1.5倍；同权重Fixed对照T07',
     'Online改变了对抗目标；检验较弱的目标驱动能否保留检测性能，并用T07隔离Online净收益。',
     {'adversarial_weight': 1.5 * 0.014579329162945357}),
    ('T22_soft_online_dynamic_adv25', 'Soft Online 动态温度对抗权重2.5倍', 3,
     '相对T15仅adversarial_weight: 基准2倍 -> 2.5倍；同权重Fixed对照T08',
     'T15刷新后对抗/检测梯度比低于T02；检验更强权重能否改善在线目标利用，并用T08隔离Online净收益。',
     {'adversarial_weight': 2.5 * 0.014579329162945357}),
):
    EXPERIMENTS[name] = dict(EXPERIMENTS['T15_soft_online_dynamic_warm25'], title=title, gpu=gpu,
        change_summary=change, hypothesis=hypothesis, **overrides)

for name, base, title, gpu in (
    ('T23_hard_online_student_warm20', 'T13_soft_online_adv2_warm20_interval10_dynamic_tau', 'Hard Online Student首次20轮', 0),
    ('T24_hard_online_student_warm25', 'T15_soft_online_dynamic_warm25', 'Hard Online Student首次25轮', 1),
    ('T25_hard_online_ema_warm20', 'T16_soft_online_dynamic_ema', 'Hard Online EMA首次20轮', 2),
    ('T26_hard_online_ema_warm25', 'T17_soft_online_dynamic_ema_warm25', 'Hard Online EMA首次25轮', 3),
):
    EXPERIMENTS[name] = dict(EXPERIMENTS[base], title=title, gpu=gpu, soft_assignment=False,
        temperature_mode='fixed', reference_experiment='C_hard_online',
        change_summary=f'相对{base.split("_")[0]}关闭Soft，Hard缓存温度固定且不参与监督；2倍权重，Fixed对照T05',
        hypothesis='与T05检验Online单组件增量，与配对Soft Online及T02组成共同配方四格消融；Hard标签不受温度及软目标更新率影响。')

for name, title, gpu, change, hypothesis, overrides in (
    ('T27_soft_online_dynamic_target025_warm25', 'Soft Online 动态温度25轮更新率0.25', 0,
     '相对T19仅online_target_update_rate: 0.5 -> 0.25；Student、动态温度及25/10日程保持不变',
     'T15/T20/T19更新率1/0.75/0.5的七域依次提高；检验进一步减小首次目标扰动是否有效，或因目标滞后而退化。',
     {'online_target_update_rate': 0.25}),
    ('T28_soft_online_dynamic_target050_warm20', 'Soft Online 动态温度20轮更新率0.5', 1,
     '相对T19仅online_warmup_epochs: 25 -> 20；Student、动态温度、更新率0.5及间隔10轮保持不变',
     '与T13/T15/T19组成首次20/25轮×更新率1/0.5的配对，检验温和更新是否允许更早利用动态域信息。',
     {'online_warmup_epochs': 20}),
):
    EXPERIMENTS[name] = dict(EXPERIMENTS['T19_soft_online_dynamic_target050'],
        title=title, gpu=gpu, change_summary=change, hypothesis=hypothesis, **overrides)

for name, base, title, gpu, change, hypothesis in (
    ('T29_soft_online_ema_target050_warm25', 'T19_soft_online_dynamic_target050',
     'Soft Online EMA目标更新率0.5首次25轮', 0,
     '相对T19仅online_feature_model: student -> ema；动态温度、更新率0.5与25/10日程不变',
     'T27更小更新率和T28更早刷新均未超过T19；保留当前最佳幅度与时机，检验EMA特征和温和目标更新的交互。'),
    ('T30_soft_online_ema_target050_warm20', 'T28_soft_online_dynamic_target050_warm20',
     'Soft Online EMA目标更新率0.5首次20轮', 1,
     '相对T28仅online_feature_model: student -> ema；动态温度、更新率0.5与20/10日程不变',
     'EMA效果依赖首次刷新时机；与T28隔离特征来源，与T16隔离更新率，与T29检验EMA及平滑下20/25轮时机。'),
):
    EXPERIMENTS[name] = dict(EXPERIMENTS[base], title=title, gpu=gpu,
        change_summary=change, hypothesis=hypothesis, online_feature_model='ema')

for name, base, title, gpu, change, hypothesis in (
    ('T31_soft_online_student_target050_warm23', 'T19_soft_online_dynamic_target050',
     'Soft Online Student更新率0.5首次23轮', 0,
     '相对T19仅online_warmup_epochs: 25 -> 23；Student、动态温度、更新率0.5及间隔10轮不变',
     'Student更新率0.5时25轮优于20轮；在已有20/25轮之间检验23轮，判断中间时点能否兼顾稳定分域与更新适应时间。'),
    ('T32_soft_online_ema_target050_warm23', 'T30_soft_online_ema_target050_warm20',
     'Soft Online EMA更新率0.5首次23轮', 1,
     '相对T30仅online_warmup_epochs: 20 -> 23；EMA、动态温度、更新率0.5及间隔10轮不变',
     'EMA与0.5更新率在20轮有正交互、25轮为负；检验23轮局部时点，并与T31直接隔离特征来源，不假定EMA与更晚刷新叠加。'),
):
    EXPERIMENTS[name] = dict(EXPERIMENTS[base], title=title, gpu=gpu,
        change_summary=change, hypothesis=hypothesis, online_warmup_epochs=23)

for name, base, title, gpu in (
    ('T33_soft_online_student_target050_adv15', 'T19_soft_online_dynamic_target050',
     'Soft Online Student更新率0.5对抗权重1.5倍', 6),
    ('T34_soft_online_ema_target050_adv15', 'T30_soft_online_ema_target050_warm20',
     'Soft Online EMA更新率0.5对抗权重1.5倍', 7),
):
    EXPERIMENTS[name] = dict(EXPERIMENTS[base], title=title, gpu=gpu,
        adversarial_weight=1.5 * 0.014579329162945357,
        change_summary=f'相对{base.split("_")[0]}仅对抗权重2倍→1.5倍；更新率0.5、特征来源及刷新日程不变，Fixed对照T07',
        hypothesis='检验温和软目标更新与对抗强度的交互；已有1.5倍Online实验采用完整目标替换，不能代替此配对。不预设当前对抗过强。')

for name, base, title, gpu, multiplier in (
    ('T35_soft_fixed_adv2_tau0375', 'T02_soft_fixed_adv2', 'Soft Fixed 权重2倍温度0.375', 0, .375),
    ('T36_soft_online_target050_tau0375', 'T19_soft_online_dynamic_target050', 'Soft Online 更新率0.5温度0.375', 1, .375),
    ('T37_soft_online_target050_tau0625', 'T19_soft_online_dynamic_target050', 'Soft Online 更新率0.5温度0.625', 6, .625),
):
    EXPERIMENTS[name] = dict(EXPERIMENTS[base], title=title, gpu=gpu,
        temperature_multiplier=multiplier,
        change_summary=f'相对{base.split("_")[0]}仅温度系数0.5→{multiplier}；初始与在线刷新共同使用此系数，其他训练参数不变',
        hypothesis='温度改变当前距离目标的软硬程度，更新率混合新旧目标，两者不等价。补齐Fixed/Online同温度配对，检验0.5在Online下是否仍合适。')

EXPERIMENT_GROUPS = {
    'soft_online_tuning_temperature_pairs': ['T35_soft_fixed_adv2_tau0375',
                                            'T36_soft_online_target050_tau0375',
                                            'T37_soft_online_target050_tau0625'],
    'soft_online_tuning_smoothed_strength': ['T33_soft_online_student_target050_adv15',
                                            'T34_soft_online_ema_target050_adv15'],
    'soft_online_tuning_warm23': ['T31_soft_online_student_target050_warm23',
                                 'T32_soft_online_ema_target050_warm23'],
    'soft_online_tuning_ema_smoothing': ['T29_soft_online_ema_target050_warm25',
                                        'T30_soft_online_ema_target050_warm20'],
    'soft_online_tuning_rate_schedule': ['T27_soft_online_dynamic_target025_warm25',
                                        'T28_soft_online_dynamic_target050_warm20'],
    'soft_online_tuning_hard_online': ['T23_hard_online_student_warm20', 'T24_hard_online_student_warm25',
                                      'T25_hard_online_ema_warm20', 'T26_hard_online_ema_warm25'],
    'soft_online_tuning_target_strength': ['T19_soft_online_dynamic_target050', 'T20_soft_online_dynamic_target075',
                                          'T21_soft_online_dynamic_adv15', 'T22_soft_online_dynamic_adv25'],
    'hard': ['00_detector_only', '01_country_multi_unique',
             '02_latent_multi_unique', '03_latent_kway_hard'],
    'soft_online': ['A_hard_fixed', 'B_soft_fixed', 'C_hard_online', 'D_soft_online'],
    'soft_online_tuning': ['T01_soft_fixed_tau025', 'T02_soft_fixed_adv2',
                           'T03_hard_online_interval10', 'T04_soft_online_dynamic_tau'],
    'soft_online_tuning_strength': ['T05_hard_fixed_adv2', 'T06_soft_fixed_adv3'],
    'soft_online_tuning_local': ['T07_soft_fixed_adv15', 'T08_soft_fixed_adv25'],
    'soft_online_tuning_calibration': ['T09_soft_fixed_adv2_tau0625', 'T10_soft_online_adv2'],
    'soft_online_tuning_online_schedule': ['T11_soft_online_adv2_warm20', 'T12_soft_online_adv2_warm20_interval10'],
    'soft_online_tuning_online_targets': ['T13_soft_online_adv2_warm20_interval10_dynamic_tau',
                                         'T14_soft_online_adv2_warm20_interval10_target025'],
    'soft_online_tuning_feature_stability': ['T15_soft_online_dynamic_warm25', 'T16_soft_online_dynamic_ema'],
    'soft_online_tuning_ema_schedule': ['T17_soft_online_dynamic_ema_warm25', 'T18_soft_online_dynamic_ema_interval5'],
}

# Each GPU executes its experiments sequentially, including evaluation.
RUN_QUEUES = {
    'soft_online_tuning_temperature_pairs': [[name] for name in EXPERIMENT_GROUPS['soft_online_tuning_temperature_pairs']],
    'soft_online_tuning_smoothed_strength': [[name] for name in EXPERIMENT_GROUPS['soft_online_tuning_smoothed_strength']],
    'soft_online_tuning_warm23': [[name] for name in EXPERIMENT_GROUPS['soft_online_tuning_warm23']],
    'soft_online_tuning_ema_smoothing': [[name] for name in EXPERIMENT_GROUPS['soft_online_tuning_ema_smoothing']],
    'soft_online_tuning_rate_schedule': [[name] for name in EXPERIMENT_GROUPS['soft_online_tuning_rate_schedule']],
    'soft_online_tuning_hard_online': [[name] for name in EXPERIMENT_GROUPS['soft_online_tuning_hard_online']],
    'soft_online_tuning_target_strength': [[name] for name in EXPERIMENT_GROUPS['soft_online_tuning_target_strength']],
    'hard': [[name] for name in EXPERIMENT_GROUPS['hard']],
    'soft_online': [['B_soft_fixed', 'A_hard_fixed'], ['C_hard_online', 'D_soft_online']],
    'soft_online_tuning': [['T01_soft_fixed_tau025', 'T03_hard_online_interval10'],
                           ['T02_soft_fixed_adv2', 'T04_soft_online_dynamic_tau']],
    'soft_online_tuning_strength': [['T05_hard_fixed_adv2'], ['T06_soft_fixed_adv3']],
    'soft_online_tuning_local': [['T07_soft_fixed_adv15'], ['T08_soft_fixed_adv25']],
    'soft_online_tuning_calibration': [['T09_soft_fixed_adv2_tau0625'], ['T10_soft_online_adv2']],
    'soft_online_tuning_online_schedule': [['T11_soft_online_adv2_warm20'], ['T12_soft_online_adv2_warm20_interval10']],
    'soft_online_tuning_online_targets': [[name] for name in EXPERIMENT_GROUPS['soft_online_tuning_online_targets']],
    'soft_online_tuning_feature_stability': [[name] for name in EXPERIMENT_GROUPS['soft_online_tuning_feature_stability']],
    'soft_online_tuning_ema_schedule': [[name] for name in EXPERIMENT_GROUPS['soft_online_tuning_ema_schedule']],
}

EVALUATION = {
    'primary_metric': 'target4_voc_map50',
    'secondary_metric': 'all7_voc_map50',
    'domains': ['Japan', 'India', 'United_States', 'Norway', 'new_Czech',
                'new_China_Drone', 'new_China_MotorBike'],
    'source_domains': ['Japan', 'India', 'United_States'],
    'target_domains': ['Norway', 'new_Czech', 'new_China_Drone', 'new_China_MotorBike'],
}


def resolve(experiment=None):
    name = experiment or DEFAULT_EXPERIMENT
    config = deepcopy(COMMON)
    config.update(deepcopy(EXPERIMENTS[name]))
    config['experiment'] = name
    if config['domain_partition'] not in ('country', 'latent'):
        raise ValueError('domain_partition must be country or latent')
    if config['adversary'] not in ('none', 'multi_expert', 'kway'):
        raise ValueError('Unsupported adversary')
    if config['adversary'] == 'none' and config['adversarial_weight'] != 0:
        raise ValueError('Disabled adversary must have zero weight')
    if not isinstance(config['fab'], bool):
        raise ValueError('fab must be a boolean')
    for key in ('soft_assignment', 'online_clustering'):
        if not isinstance(config[key], bool):
            raise ValueError(f'{key} must be a boolean')
    if config['soft_assignment'] or config['online_clustering']:
        if config['adversary'] != 'kway' or config['domain_partition'] != 'latent':
            raise ValueError('Soft/Online require the latent-domain K-way adversary')
    if config['temperature_multiplier'] <= 0:
        raise ValueError('temperature_multiplier must be positive')
    if config['temperature_mode'] not in ('fixed', 'source_margin'):
        raise ValueError('Unsupported temperature mode')
    if config['temperature_mode'] != 'fixed' and not (config['soft_assignment'] and config['online_clustering']):
        raise ValueError('Dynamic temperature requires Soft Online')
    if config['online_warmup_epochs'] < 1 or config['online_refresh_interval'] < 1:
        raise ValueError('Online warmup and refresh interval must be positive')
    if not 0 < config['online_target_update_rate'] <= 1:
        raise ValueError('Online target update rate must be in (0, 1]')
    if config['online_target_update_rate'] != 1 and not (config['soft_assignment'] and config['online_clustering']):
        raise ValueError('Target smoothing requires Soft Online')
    if config['online_feature_model'] not in ('student', 'ema'):
        raise ValueError('Online feature model must be student or ema')
    if config['online_feature_model'] != 'student' and not config['online_clustering']:
        raise ValueError('EMA clustering features require Online')
    config['align_type'] = config.get('align_type', 'triplet' if config['fab'] else 'none')
    if config['align_type'] not in ('none', 'triplet', 'supcon'):
        raise ValueError('align_type must be none, triplet or supcon')
    config['fab'] = config['align_type'] == 'triplet'
    config['supcon_temp'] = config.get('supcon_temp', 0.07)
    if config['supcon_temp'] <= 0:
        raise ValueError('supcon_temp must be positive')
    return config

# Matched source-margin versus fixed-actual-temperature interventions.
EXPERIMENTS.update({'M02_ema25_r050_fixedT': {'epochs': 100,
                           'seed': 11,
                           'batch_size': 12,
                           'num_workers': 8,
                           'nominal_lr': 0.01,
                           'min_lr_ratio': 0.01,
                           'momentum': 0.937,
                           'weight_decay': 0.0005,
                           'critic_lr': 1e-05,
                           'critic_betas': [0.9, 0.999],
                           'gradient_clip': 2.0,
                           'detection_weight': 1.0,
                           'fab_weight': 0.3,
                           'soft_assignment': True,
                           'online_clustering': True,
                           'temperature_multiplier': 0.5,
                           'temperature_mode': 'fixed',
                           'gradient_probe_steps': [0, 265, 531, 796],
                           'online_warmup_epochs': 25,
                           'online_refresh_interval': 10,
                           'online_target_update_rate': 0.5,
                           'online_feature_model': 'ema',
                           'title': 'T29配方固定实际温度',
                           'gpu': 1,
                           'domain_partition': 'latent',
                           'adversary': 'kway',
                           'fab': True,
                           'adversarial_weight': 0.029158658325890714,
                           'reference_experiment': 'T29_soft_online_ema_target050_warm25',
                           'change_summary': '仅temperature_mode: source_margin '
                                             '-> fixed；实际温度固定初始T0',
                           'hypothesis': '隔离刷新时温度重标定对软目标、对抗梯度及检测结果的作用',
                           'primary_metric': 'all7_voc_map50',
                           'experiment': 'M02_ema25_r050_fixedT'},
 'M04_student25_r100_fixedT': {'epochs': 100,
                               'seed': 11,
                               'batch_size': 12,
                               'num_workers': 8,
                               'nominal_lr': 0.01,
                               'min_lr_ratio': 0.01,
                               'momentum': 0.937,
                               'weight_decay': 0.0005,
                               'critic_lr': 1e-05,
                               'critic_betas': [0.9, 0.999],
                               'gradient_clip': 2.0,
                               'detection_weight': 1.0,
                               'fab_weight': 0.3,
                               'soft_assignment': True,
                               'online_clustering': True,
                               'temperature_multiplier': 0.5,
                               'temperature_mode': 'fixed',
                               'gradient_probe_steps': [0, 265, 531, 796],
                               'online_warmup_epochs': 25,
                               'online_refresh_interval': 10,
                               'online_target_update_rate': 1.0,
                               'online_feature_model': 'student',
                               'title': 'T15配方固定实际温度',
                               'gpu': 7,
                               'domain_partition': 'latent',
                               'adversary': 'kway',
                               'fab': True,
                               'adversarial_weight': 0.029158658325890714,
                               'reference_experiment': 'T15_soft_online_dynamic_warm25',
                               'change_summary': '仅temperature_mode: '
                                                 'source_margin -> '
                                                 'fixed；实际温度固定初始T0',
                               'hypothesis': '隔离刷新时温度重标定对软目标、对抗梯度及检测结果的作用',
                               'primary_metric': 'all7_voc_map50',
                               'experiment': 'M04_student25_r100_fixedT'},
 'M03_ema20_r050_fixedT': {'epochs': 100,
                           'seed': 11,
                           'batch_size': 12,
                           'num_workers': 8,
                           'nominal_lr': 0.01,
                           'min_lr_ratio': 0.01,
                           'momentum': 0.937,
                           'weight_decay': 0.0005,
                           'critic_lr': 1e-05,
                           'critic_betas': [0.9, 0.999],
                           'gradient_clip': 2.0,
                           'detection_weight': 1.0,
                           'fab_weight': 0.3,
                           'soft_assignment': True,
                           'online_clustering': True,
                           'temperature_multiplier': 0.5,
                           'temperature_mode': 'fixed',
                           'gradient_probe_steps': [0, 265, 531, 796],
                           'online_warmup_epochs': 20,
                           'online_refresh_interval': 10,
                           'online_target_update_rate': 0.5,
                           'online_feature_model': 'ema',
                           'title': 'T30配方固定实际温度',
                           'gpu': 6,
                           'domain_partition': 'latent',
                           'adversary': 'kway',
                           'fab': True,
                           'adversarial_weight': 0.029158658325890714,
                           'reference_experiment': 'T30_soft_online_ema_target050_warm20',
                           'change_summary': '仅temperature_mode: source_margin '
                                             '-> fixed；实际温度固定初始T0',
                           'hypothesis': '隔离刷新时温度重标定对软目标、对抗梯度及检测结果的作用',
                           'primary_metric': 'all7_voc_map50',
                           'experiment': 'M03_ema20_r050_fixedT'},
 'M01_student25_r050_fixedT': {'epochs': 100,
                               'seed': 11,
                               'batch_size': 12,
                               'num_workers': 8,
                               'nominal_lr': 0.01,
                               'min_lr_ratio': 0.01,
                               'momentum': 0.937,
                               'weight_decay': 0.0005,
                               'critic_lr': 1e-05,
                               'critic_betas': [0.9, 0.999],
                               'gradient_clip': 2.0,
                               'detection_weight': 1.0,
                               'fab_weight': 0.3,
                               'soft_assignment': True,
                               'online_clustering': True,
                               'temperature_multiplier': 0.5,
                               'temperature_mode': 'fixed',
                               'gradient_probe_steps': [0, 265, 531, 796],
                               'online_warmup_epochs': 25,
                               'online_refresh_interval': 10,
                               'online_target_update_rate': 0.5,
                               'online_feature_model': 'student',
                               'title': 'T19配方固定实际温度',
                               'gpu': 0,
                               'domain_partition': 'latent',
                               'adversary': 'kway',
                               'fab': True,
                               'adversarial_weight': 0.029158658325890714,
                               'reference_experiment': 'T19_soft_online_dynamic_target050',
                               'change_summary': '仅temperature_mode: '
                                                 'source_margin -> '
                                                 'fixed；实际温度固定初始T0',
                               'hypothesis': '隔离刷新时温度重标定对软目标、对抗梯度及检测结果的作用',
                               'primary_metric': 'all7_voc_map50',
                               'experiment': 'M01_student25_r050_fixedT'}})
EXPERIMENT_GROUPS['soft_online_mechanism_fixed_temperature'] = ['M02_ema25_r050_fixedT', 'M04_student25_r100_fixedT', 'M03_ema20_r050_fixedT', 'M01_student25_r050_fixedT']
RUN_QUEUES['soft_online_mechanism_fixed_temperature'] = [['M02_ema25_r050_fixedT'], ['M04_student25_r100_fixedT'], ['M03_ema20_r050_fixedT'], ['M01_student25_r050_fixedT']]

EXPERIMENTS.update({'J01_student_r100_soft_centers': {'epochs': 100,
                                   'seed': 11,
                                   'batch_size': 12,
                                   'num_workers': 8,
                                   'nominal_lr': 0.01,
                                   'min_lr_ratio': 0.01,
                                   'momentum': 0.937,
                                   'weight_decay': 0.0005,
                                   'critic_lr': 1e-05,
                                   'critic_betas': [0.9, 0.999],
                                   'gradient_clip': 2.0,
                                   'detection_weight': 1.0,
                                   'fab_weight': 0.3,
                                   'soft_assignment': True,
                                   'online_clustering': True,
                                   'temperature_multiplier': 0.5,
                                   'temperature_mode': 'fixed',
                                   'gradient_probe_steps': [0, 265, 531, 796],
                                   'online_warmup_epochs': 25,
                                   'online_refresh_interval': 10,
                                   'online_target_update_rate': 1.0,
                                   'online_feature_model': 'student',
                                   'title': 'Soft中心 student r=1.0',
                                   'gpu': 4,
                                   'domain_partition': 'latent',
                                   'adversary': 'kway',
                                   'fab': True,
                                   'adversarial_weight': 0.029158658325890714,
                                   'reference_experiment': 'M04_student25_r100_fixedT',
                                   'change_summary': '仅在线中心拟合由硬K-means改为固定T0的软归属加权中心优化',
                                   'hypothesis': '让在线中心与软监督共享距离softmax目标，检验中心估计与软归属的一致性是否改善联合检测表现',
                                   'primary_metric': 'all7_voc_map50',
                                   'experiment': 'J01_student_r100_soft_centers',
                                   'online_center_fit': 'soft'},
 'J02_student_r050_soft_centers': {'epochs': 100,
                                   'seed': 11,
                                   'batch_size': 12,
                                   'num_workers': 8,
                                   'nominal_lr': 0.01,
                                   'min_lr_ratio': 0.01,
                                   'momentum': 0.937,
                                   'weight_decay': 0.0005,
                                   'critic_lr': 1e-05,
                                   'critic_betas': [0.9, 0.999],
                                   'gradient_clip': 2.0,
                                   'detection_weight': 1.0,
                                   'fab_weight': 0.3,
                                   'soft_assignment': True,
                                   'online_clustering': True,
                                   'temperature_multiplier': 0.5,
                                   'temperature_mode': 'fixed',
                                   'gradient_probe_steps': [0, 265, 531, 796],
                                   'online_warmup_epochs': 25,
                                   'online_refresh_interval': 10,
                                   'online_target_update_rate': 0.5,
                                   'online_feature_model': 'student',
                                   'title': 'Soft中心 student r=0.5',
                                   'gpu': 5,
                                   'domain_partition': 'latent',
                                   'adversary': 'kway',
                                   'fab': True,
                                   'adversarial_weight': 0.029158658325890714,
                                   'reference_experiment': 'M01_student25_r050_fixedT',
                                   'change_summary': '仅在线中心拟合由硬K-means改为固定T0的软归属加权中心优化',
                                   'hypothesis': '让在线中心与软监督共享距离softmax目标，检验中心估计与软归属的一致性是否改善联合检测表现',
                                   'primary_metric': 'all7_voc_map50',
                                   'experiment': 'J02_student_r050_soft_centers',
                                   'online_center_fit': 'soft'},
 'J03_ema_r100_soft_centers': {'epochs': 100,
                               'seed': 11,
                               'batch_size': 12,
                               'num_workers': 8,
                               'nominal_lr': 0.01,
                               'min_lr_ratio': 0.01,
                               'momentum': 0.937,
                               'weight_decay': 0.0005,
                               'critic_lr': 1e-05,
                               'critic_betas': [0.9, 0.999],
                               'gradient_clip': 2.0,
                               'detection_weight': 1.0,
                               'fab_weight': 0.3,
                               'soft_assignment': True,
                               'online_clustering': True,
                               'temperature_multiplier': 0.5,
                               'temperature_mode': 'fixed',
                               'gradient_probe_steps': [0, 265, 531, 796],
                               'online_warmup_epochs': 25,
                               'online_refresh_interval': 10,
                               'online_target_update_rate': 1.0,
                               'online_feature_model': 'ema',
                               'title': 'Soft中心 ema r=1.0',
                               'gpu': 6,
                               'domain_partition': 'latent',
                               'adversary': 'kway',
                               'fab': True,
                               'adversarial_weight': 0.029158658325890714,
                               'reference_experiment': 'M06_ema25_r100_fixedT',
                               'change_summary': '仅在线中心拟合由硬K-means改为固定T0的软归属加权中心优化',
                               'hypothesis': '让在线中心与软监督共享距离softmax目标，检验中心估计与软归属的一致性是否改善联合检测表现',
                               'primary_metric': 'all7_voc_map50',
                               'experiment': 'J03_ema_r100_soft_centers',
                               'online_center_fit': 'soft'},
 'J04_ema_r050_soft_centers': {'epochs': 100,
                               'seed': 11,
                               'batch_size': 12,
                               'num_workers': 8,
                               'nominal_lr': 0.01,
                               'min_lr_ratio': 0.01,
                               'momentum': 0.937,
                               'weight_decay': 0.0005,
                               'critic_lr': 1e-05,
                               'critic_betas': [0.9, 0.999],
                               'gradient_clip': 2.0,
                               'detection_weight': 1.0,
                               'fab_weight': 0.3,
                               'soft_assignment': True,
                               'online_clustering': True,
                               'temperature_multiplier': 0.5,
                               'temperature_mode': 'fixed',
                               'gradient_probe_steps': [0, 265, 531, 796],
                               'online_warmup_epochs': 25,
                               'online_refresh_interval': 10,
                               'online_target_update_rate': 0.5,
                               'online_feature_model': 'ema',
                               'title': 'Soft中心 ema r=0.5',
                               'gpu': 7,
                               'domain_partition': 'latent',
                               'adversary': 'kway',
                               'fab': True,
                               'adversarial_weight': 0.029158658325890714,
                               'reference_experiment': 'M02_ema25_r050_fixedT',
                               'change_summary': '仅在线中心拟合由硬K-means改为固定T0的软归属加权中心优化',
                               'hypothesis': '让在线中心与软监督共享距离softmax目标，检验中心估计与软归属的一致性是否改善联合检测表现',
                               'primary_metric': 'all7_voc_map50',
                               'experiment': 'J04_ema_r050_soft_centers',
                               'online_center_fit': 'soft'}})

EXPERIMENTS.update({'S01_J02_supcon_T007': {'epochs': 100,
                         'seed': 11,
                         'batch_size': 12,
                         'num_workers': 8,
                         'nominal_lr': 0.01,
                         'min_lr_ratio': 0.01,
                         'momentum': 0.937,
                         'weight_decay': 0.0005,
                         'critic_lr': 1e-05,
                         'critic_betas': [0.9, 0.999],
                         'gradient_clip': 2.0,
                         'detection_weight': 1.0,
                         'fab_weight': 0.3,
                         'soft_assignment': True,
                         'online_clustering': True,
                         'temperature_multiplier': 0.5,
                         'temperature_mode': 'fixed',
                         'gradient_probe_steps': [0, 265, 531, 796],
                         'online_warmup_epochs': 25,
                         'online_refresh_interval': 10,
                         'online_target_update_rate': 0.5,
                         'online_feature_model': 'student',
                         'title': 'J02 FAB替换为SupCon',
                         'gpu': 4,
                         'domain_partition': 'latent',
                         'adversary': 'kway',
                         'fab': False,
                         'adversarial_weight': 0.029158658325890714,
                         'reference_experiment': 'J02_student_r050_soft_centers',
                         'change_summary': '内容对齐 FAB → SupCon；权重0.3、温度0.07',
                         'hypothesis': '检验全批同类正样本监督能否改善J02的检测泛化',
                         'primary_metric': 'all7_voc_map50',
                         'experiment': 'S01_J02_supcon_T007',
                         'online_center_fit': 'soft',
                         'align_type': 'supcon',
                         'supcon_temp': 0.07}})
