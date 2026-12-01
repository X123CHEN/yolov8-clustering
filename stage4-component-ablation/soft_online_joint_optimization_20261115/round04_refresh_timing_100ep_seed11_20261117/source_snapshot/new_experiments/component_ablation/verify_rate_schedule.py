"""Verify the two scalar changes against the completed T19 configuration."""
import filecmp

from component_config import resolve
from new_experiments.component_ablation.workflow import atomic_json, read_json


def verify(suite):
    previous = suite.parent / 'round10_hard_online_100ep_seed11_20261101'
    assert read_json(previous / 'verification.json')['passed']
    baseline_path = (suite.parent / 'round09_target_strength_100ep_seed11_20261101'
                     / 'configs/T19_soft_online_dynamic_target050.json')
    baseline = read_json(baseline_path)
    assert baseline == resolve('T19_soft_online_dynamic_target050')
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
    metadata = {'experiment', 'title', 'gpu', 'change_summary', 'hypothesis'}
    changes = [
        ('T27_soft_online_dynamic_target025_warm25', 'online_target_update_rate', .25, 0),
        ('T28_soft_online_dynamic_target050_warm20', 'online_warmup_epochs', 20, 1)]
    assert set(read_json(suite / 'status.json')['jobs']) == {row[0] for row in changes}
    schedules = {}
    for name, parameter, value, gpu in changes:
        config = resolve(name)
        assert config == read_json(suite / 'configs' / f'{name}.json')
        assert {k for k in config if config[k] != baseline[k]} - metadata == {parameter}
        assert config[parameter] == value and config['gpu'] == gpu
        assert (config['epochs'], config['seed'], config['batch_size'], config['num_workers']) == (100, 11, 12, 8)
        warmup = config['online_warmup_epochs']
        schedules[name] = [e for e in range(100) if refresh_due(e, warmup, 10, 0)]
        assert schedules[name] == list(range(warmup, 100, 10))
    verify_standard_confidence()
    atomic_json(suite / 'verification.json', dict(passed=True,
        scope='scalar_differences_against_archived_T19_and_unchanged_training_source',
        baseline_config=str(baseline_path), unchanged_python_sources=unchanged,
        training_algorithm_unchanged=True, standard_decoder_unchanged=True,
        gpu_training_smoke_repeated=False,
        single_parameter_differences={n: {p: v} for n, p, v, _ in changes},
        refresh_epochs_after_completed_training=schedules))
    print('RATE_SCHEDULE_VERIFICATION_PASSED', flush=True)
