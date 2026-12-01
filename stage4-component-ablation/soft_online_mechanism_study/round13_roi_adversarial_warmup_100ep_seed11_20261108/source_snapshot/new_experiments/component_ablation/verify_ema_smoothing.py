"""Verify EMA feature selection with the already exercised soft-target smoothing."""
import filecmp

from component_config import resolve
from new_experiments.component_ablation.workflow import atomic_json, read_json


def verify(suite):
    previous = suite.parent / 'round11_rate_schedule_100ep_seed11_20261102'
    assert read_json(previous / 'diagnostics/final_verification.json')['passed']
    changed = {'component_config.py', 'new_experiments/component_ablation/workflow.py',
               'new_experiments/component_ablation/tuning.py'}
    unchanged = []
    for old in (previous / 'source_snapshot').rglob('*.py'):
        relative = str(old.relative_to(previous / 'source_snapshot'))
        if relative not in changed:
            assert filecmp.cmp(old, suite / 'source_snapshot' / relative, shallow=False), relative
            unchanged.append(relative)
    from new_experiments.component_ablation.latent_domain import refresh_due
    from new_experiments.component_ablation.evaluation import verify_standard_confidence
    pairs = [
        ('T29_soft_online_ema_target050_warm25', 'T19_soft_online_dynamic_target050',
         'round09_target_strength_100ep_seed11_20261101', 'T17_soft_online_dynamic_ema_warm25', 0, 25),
        ('T30_soft_online_ema_target050_warm20', 'T28_soft_online_dynamic_target050_warm20',
         previous.name, 'T16_soft_online_dynamic_ema', 1, 20)]
    metadata = {'experiment', 'title', 'gpu', 'change_summary', 'hypothesis'}
    assert set(read_json(suite / 'status.json')['jobs']) == {row[0] for row in pairs}
    schedules = {}
    for name, baseline_name, batch, full_rate_name, gpu, warmup in pairs:
        baseline = read_json(suite.parent / batch / 'configs' / f'{baseline_name}.json')
        assert baseline == resolve(baseline_name)
        config = resolve(name)
        assert config == read_json(suite / 'configs' / f'{name}.json')
        assert {k for k in config if config[k] != baseline[k]} - metadata == {'online_feature_model'}
        full_rate = resolve(full_rate_name)
        assert {k for k in config if config[k] != full_rate[k]} - metadata == {'online_target_update_rate'}
        assert config['online_feature_model'] == 'ema' and config['online_target_update_rate'] == .5
        assert config['soft_assignment'] and config['online_clustering'] and config['gpu'] == gpu
        assert config['temperature_mode'] == 'source_margin' and config['temperature_multiplier'] == .5
        assert config['adversarial_weight'] == .029158658325890714
        assert (config['epochs'], config['seed'], config['batch_size'], config['num_workers']) == (100, 11, 12, 8)
        assert config['online_warmup_epochs'] == warmup and config['online_refresh_interval'] == 10
        schedules[name] = [e for e in range(100) if refresh_due(e, warmup, 10, 0)]
        assert schedules[name] == list(range(warmup, 100, 10))
    training = (suite / 'source_snapshot/new_experiments/component_ablation/training.py').read_text()
    assert "feature_model = ema.ema if components['online_feature_model'] == 'ema' else model" in training
    assert 'cache.refresh(feature_model, epoch, args.batch_size, args.num_workers)' in training
    verify_standard_confidence()
    atomic_json(suite / 'verification.json', dict(passed=True,
        scope='paired_feature_and_target_rate_configuration_unchanged_training_source',
        unchanged_python_sources=unchanged, training_algorithm_unchanged=True,
        standard_decoder_unchanged=True, gpu_training_smoke_repeated=False,
        student_controls={n:b for n,b,*_ in pairs},
        ema_full_rate_controls={row[0]:row[3] for row in pairs},
        refresh_epochs_after_completed_training=schedules))
    print('EMA_SMOOTHING_VERIFICATION_PASSED', flush=True)
