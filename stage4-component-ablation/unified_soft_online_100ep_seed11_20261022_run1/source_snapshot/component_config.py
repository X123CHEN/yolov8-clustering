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
    'online_warmup_epochs': 10,
    'online_refresh_interval': 5,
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

EXPERIMENT_GROUPS = {
    'hard': ['00_detector_only', '01_country_multi_unique',
             '02_latent_multi_unique', '03_latent_kway_hard'],
    'soft_online': ['A_hard_fixed', 'B_soft_fixed', 'C_hard_online', 'D_soft_online'],
}

# Each GPU executes its experiments sequentially, including evaluation.
RUN_QUEUES = {
    'hard': [[name] for name in EXPERIMENT_GROUPS['hard']],
    'soft_online': [['B_soft_fixed', 'A_hard_fixed'], ['C_hard_online', 'D_soft_online']],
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
    if config['online_warmup_epochs'] < 1 or config['online_refresh_interval'] < 1:
        raise ValueError('Online warmup and refresh interval must be positive')
    return config
