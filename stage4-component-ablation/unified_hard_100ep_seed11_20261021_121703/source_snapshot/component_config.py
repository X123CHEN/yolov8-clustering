"""Shared S4 training protocol and the four hard-domain component presets."""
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
}

# Adversary and FAB are independent switches. Hard labels remain fixed throughout training.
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
        'adversary': 'kway_hard', 'fab': True,
        'adversarial_weight': 0.014579329162945357,
    },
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
    if config['adversary'] not in ('none', 'multi_expert', 'kway_hard'):
        raise ValueError('Unsupported hard-domain adversary')
    if config['adversary'] == 'none' and config['adversarial_weight'] != 0:
        raise ValueError('Disabled adversary must have zero weight')
    if not isinstance(config['fab'], bool):
        raise ValueError('fab must be a boolean')
    return config
