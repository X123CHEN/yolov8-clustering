"""Check schedule-only refinements against the exercised EMA-feature trainer."""
import filecmp

from component_config import resolve
from new_experiments.component_ablation.workflow import atomic_json, read_json


def verify(suite):
    previous = suite.parent / 'round07_feature_stability_100ep_seed11_20261030'
    reference, snapshot = previous / 'source_snapshot', suite / 'source_snapshot'
    assert read_json(previous / 'verification.json')['passed']
    assert read_json(previous / 'diagnostics/final_verification.json')['standard_protocol_matches']
    changed = {'component_config.py', 'new_experiments/component_ablation/workflow.py',
               'new_experiments/component_ablation/tuning.py'}
    unchanged = []
    for old in reference.rglob('*.py'):
        relative = str(old.relative_to(reference))
        if relative not in changed:
            assert filecmp.cmp(old, snapshot / relative, shallow=False), relative
            unchanged.append(relative)
    baseline = resolve('T16_soft_online_dynamic_ema')
    metadata = {'experiment', 'title', 'gpu', 'change_summary', 'hypothesis'}
    from new_experiments.component_ablation.latent_domain import refresh_due
    schedules = {}
    for name, parameter, value, gpu in [
            ('T17_soft_online_dynamic_ema_warm25', 'online_warmup_epochs', 25, 2),
            ('T18_soft_online_dynamic_ema_interval5', 'online_refresh_interval', 5, 3)]:
        config = resolve(name)
        assert config == read_json(suite / 'configs' / f'{name}.json')
        assert {key for key in config if config[key] != baseline[key]} - metadata == {parameter}
        assert config[parameter] == value and config['gpu'] == gpu
        assert (config['epochs'], config['seed'], config['batch_size'], config['num_workers']) == (100, 11, 12, 8)
        assert config['online_feature_model'] == 'ema' and config['temperature_mode'] == 'source_margin'
        assert config['online_target_update_rate'] == 1 and config['adversarial_weight'] == 0.029158658325890714
        warmup, interval = config['online_warmup_epochs'], config['online_refresh_interval']
        epochs = [e for e in range(100) if refresh_due(e, warmup, interval, 0)]
        assert epochs == list(range(warmup, 100, interval))
        assert not any(refresh_due(e, warmup, interval, e) for e in epochs)
        schedules[name] = epochs
    from new_experiments.component_ablation.evaluation import verify_standard_confidence
    verify_standard_confidence()
    atomic_json(suite / 'verification.json', dict(passed=True,
        scope='schedule_only_configuration_and_exercised_ema_feature_training_source',
        reference_verification=str(previous / 'verification.json'), unchanged_python_sources=unchanged,
        training_algorithm_unchanged=True, standard_decoder_unchanged=True,
        gpu_training_smoke_repeated=False, refresh_epochs_after_completed_training=schedules))
    print('EMA_SCHEDULE_VERIFICATION_PASSED', flush=True)
