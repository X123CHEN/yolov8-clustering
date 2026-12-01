"""Verify the adversarial-weight-only change against completed Online controls."""
import filecmp
from component_config import resolve
from new_experiments.component_ablation.workflow import atomic_json, read_json


def verify(suite):
    previous = suite.parent / 'round12_ema_smoothing_100ep_seed11_20261103'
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
        ('T33_soft_online_student_target050_adv15', 'T19_soft_online_dynamic_target050',
         'round09_target_strength_100ep_seed11_20261101', 6, 'student', 25),
        ('T34_soft_online_ema_target050_adv15', 'T30_soft_online_ema_target050_warm20',
         previous.name, 7, 'ema', 20)]
    metadata = {'experiment', 'title', 'gpu', 'change_summary', 'hypothesis'}
    assert set(read_json(suite / 'status.json')['jobs']) == {p[0] for p in pairs}
    for name, control, batch, gpu, feature, warmup in pairs:
        base = read_json(suite.parent / batch / 'configs' / f'{control}.json')
        assert base == resolve(control)
        config = resolve(name)
        assert config == read_json(suite / 'configs' / f'{name}.json')
        assert {k for k in config if config[k] != base[k]} - metadata == {'adversarial_weight'}
        assert config['adversarial_weight'] == resolve('T07_soft_fixed_adv15')['adversarial_weight']
        assert config['gpu'] == gpu and config['online_feature_model'] == feature
        assert config['online_target_update_rate'] == .5 and config['online_warmup_epochs'] == warmup
        assert config['online_refresh_interval'] == 10 and config['epochs'] == 100
    from new_experiments.component_ablation.evaluation import verify_standard_confidence
    verify_standard_confidence()
    atomic_json(suite / 'verification.json', dict(passed=True,
        scope='paired_adversarial_weight_and_unchanged_training_source',
        unchanged_python_sources=unchanged, training_algorithm_unchanged=True,
        standard_decoder_unchanged=True, gpu_training_smoke_repeated=False,
        direct_controls={p[0]: p[1] for p in pairs}))
    print('SMOOTHED_STRENGTH_VERIFICATION_PASSED', flush=True)
