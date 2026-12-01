"""Verify paired Hard Online configurations and unchanged training code."""
import filecmp
import numpy as np
import torch
from component_config import resolve
from new_experiments.component_ablation.workflow import atomic_json, read_json


def verify(suite):
    previous = suite.parent / 'round09_target_strength_100ep_seed11_20261101'
    assert read_json(previous / 'verification.json')['passed']
    assert read_json(previous / 'diagnostics/final_verification.json')['standard_protocol_matches']
    changed = {'component_config.py', 'new_experiments/component_ablation/workflow.py',
               'new_experiments/component_ablation/tuning.py'}
    unchanged = []
    for old in (previous / 'source_snapshot').rglob('*.py'):
        relative = str(old.relative_to(previous / 'source_snapshot'))
        if relative not in changed:
            assert filecmp.cmp(old, suite / 'source_snapshot' / relative, shallow=False), relative
            unchanged.append(relative)
    from new_experiments.component_ablation.latent_domain import refresh_due, DomainTargetCache
    from new_experiments.component_ablation.evaluation import verify_standard_confidence
    pairs = [
        ('T23_hard_online_student_warm20', 'T13_soft_online_adv2_warm20_interval10_dynamic_tau', 0, 'student', 20),
        ('T24_hard_online_student_warm25', 'T15_soft_online_dynamic_warm25', 1, 'student', 25),
        ('T25_hard_online_ema_warm20', 'T16_soft_online_dynamic_ema', 2, 'ema', 20),
        ('T26_hard_online_ema_warm25', 'T17_soft_online_dynamic_ema_warm25', 3, 'ema', 25)]
    metadata = {'experiment','title','gpu','change_summary','hypothesis','reference_experiment'}
    schedules = {}
    for name, soft, gpu, feature, warmup in pairs:
        c, baseline = resolve(name), resolve(soft)
        assert c == read_json(suite / 'configs' / f'{name}.json')
        assert {k for k in c if c[k] != baseline[k]} - metadata == {'soft_assignment', 'temperature_mode'}
        assert c['temperature_mode'] == 'fixed'
        assert not c['soft_assignment'] and c['online_clustering'] and c['gpu'] == gpu
        assert c['adversarial_weight'] == .029158658325890714 and c['online_feature_model'] == feature
        assert (c['epochs'],c['seed'],c['batch_size'],c['num_workers']) == (100,11,12,8)
        assert c['online_warmup_epochs']==warmup and c['online_refresh_interval']==10
        schedule = [e for e in range(100) if refresh_due(e,warmup,10,0)]
        assert schedule == list(range(warmup,100,10))
        schedules[name] = schedule
    # Hard targets must remain integer assignments even when the cached soft probabilities change.
    path = suite.parent / 'round07_feature_stability_100ep_seed11_20261030/T15_soft_online_dynamic_warm25/domain_cache/epoch_025.npz'
    with np.load(path) as data:
        cache = DomainTargetCache.__new__(DomainTargetCache)
        cache.mode, cache.hard, cache.soft = 'hard', data['hard'].copy(), data['soft'].copy()
    indices = torch.tensor([0,1,10,100,1000,12741])
    original, _ = cache.batch(indices,torch.device('cpu'))
    cache.soft[:] = .5
    perturbed, _ = cache.batch(indices,torch.device('cpu'))
    assert original.dtype == torch.long and original.ndim==1
    assert torch.equal(original,perturbed) and np.array_equal(original.numpy(),cache.hard[indices.numpy()])
    training = (suite / 'source_snapshot/new_experiments/component_ablation/training.py').read_text()
    assert 'domain_loss = soft_domain_loss if soft else hard_domain_loss' in training
    verify_standard_confidence()
    atomic_json(suite / 'verification.json',dict(passed=True,
        scope='paired_soft_switch_configuration_unchanged_training_and_hard_target_selection',
        unchanged_python_sources=unchanged,training_algorithm_unchanged=True,standard_decoder_unchanged=True,
        hard_targets_ignore_soft_probabilities=True,gpu_training_smoke_repeated=False,
        paired_soft_experiments={name:soft for name,soft,*_ in pairs},refresh_epochs_after_completed_training=schedules))
    print('HARD_ONLINE_VERIFICATION_PASSED',flush=True)
