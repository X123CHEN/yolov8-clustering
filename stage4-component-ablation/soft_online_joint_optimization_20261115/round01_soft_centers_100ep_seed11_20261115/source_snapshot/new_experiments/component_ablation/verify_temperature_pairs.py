"""Check temperature-only variants and their matched Fixed controls."""
import filecmp
from component_config import resolve
from new_experiments.component_ablation.workflow import atomic_json, read_json


def verify(suite):
    previous = suite.parent / 'round14_smoothed_strength_100ep_seed11_20261103'
    assert read_json(previous / 'diagnostics/final_verification.json')['passed']
    changed = {'component_config.py', 'new_experiments/component_ablation/workflow.py',
               'new_experiments/component_ablation/tuning.py'}
    unchanged = []
    for old in (previous / 'source_snapshot').rglob('*.py'):
        relative = str(old.relative_to(previous / 'source_snapshot'))
        if relative not in changed:
            assert filecmp.cmp(old, suite / 'source_snapshot' / relative, shallow=False), relative
            unchanged.append(relative)
    pairs = [
        ('T35_soft_fixed_adv2_tau0375', 'T02_soft_fixed_adv2', 'round01_100ep_seed11_20261024', 0, .375),
        ('T36_soft_online_target050_tau0375', 'T19_soft_online_dynamic_target050', 'round09_target_strength_100ep_seed11_20261101', 1, .375),
        ('T37_soft_online_target050_tau0625', 'T19_soft_online_dynamic_target050', 'round09_target_strength_100ep_seed11_20261101', 6, .625)]
    metadata = {'experiment', 'title', 'gpu', 'change_summary', 'hypothesis'}
    assert set(read_json(suite / 'status.json')['jobs']) == {p[0] for p in pairs}
    for name, control, batch, gpu, multiplier in pairs:
        base = read_json(suite.parent / batch / 'configs' / f'{control}.json')
        if not base['online_clustering']:
            assert set(resolve(control)) - set(base) == {'online_feature_model', 'online_target_update_rate'}
            base.update(online_feature_model='student', online_target_update_rate=1.0)
        assert base == resolve(control)
        config = resolve(name)
        assert config == read_json(suite / 'configs' / f'{name}.json')
        assert {k for k in config if config[k] != base[k]} - metadata == {'temperature_multiplier'}
        assert config['temperature_multiplier'] == multiplier and config['gpu'] == gpu
        assert config['adversarial_weight'] == .029158658325890714 and config['epochs'] == 100
        if config['online_clustering']:
            assert config['online_feature_model'] == 'student'
            assert config['online_target_update_rate'] == .5 and config['online_warmup_epochs'] == 25
            assert config['online_refresh_interval'] == 10 and config['temperature_mode'] == 'source_margin'
    fixed = resolve('T09_soft_fixed_adv2_tau0625')
    archived_fixed = read_json(suite.parent / 'round04_calibration_100ep_seed11_20261028/configs/T09_soft_fixed_adv2_tau0625.json')
    assert not archived_fixed['online_clustering']
    assert set(fixed) - set(archived_fixed) == {'online_feature_model', 'online_target_update_rate'}
    archived_fixed.update(online_feature_model='student', online_target_update_rate=1.0)
    assert fixed == archived_fixed
    assert {k for k in fixed if fixed[k] != resolve('T02_soft_fixed_adv2')[k]} - metadata == {'temperature_multiplier'}
    from new_experiments.component_ablation.evaluation import verify_standard_confidence
    verify_standard_confidence()
    atomic_json(suite / 'verification.json', dict(passed=True,
        scope='temperature_only_and_unchanged_training_source', unchanged_python_sources=unchanged,
        training_algorithm_unchanged=True, standard_decoder_unchanged=True,
        direct_controls={p[0]: p[1] for p in pairs}, reused_fixed_control='T09_soft_fixed_adv2_tau0625'))
    print('TEMPERATURE_PAIRS_VERIFICATION_PASSED', flush=True)
