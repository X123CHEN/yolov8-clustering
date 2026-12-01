"""Verify a local first-refresh timing change against completed controls."""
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
    from new_experiments.component_ablation.latent_domain import refresh_due
    from new_experiments.component_ablation.evaluation import verify_standard_confidence
    pairs = [
        ('T31_soft_online_student_target050_warm23', 'T19_soft_online_dynamic_target050',
         'round09_target_strength_100ep_seed11_20261101', 0, 'student'),
        ('T32_soft_online_ema_target050_warm23', 'T30_soft_online_ema_target050_warm20', previous.name, 1, 'ema')]
    metadata = {'experiment', 'title', 'gpu', 'change_summary', 'hypothesis'}
    assert set(read_json(suite / 'status.json')['jobs']) == {p[0] for p in pairs}
    for name, control, batch, gpu, feature in pairs:
        base = read_json(suite.parent / batch / 'configs' / f'{control}.json')
        assert base == resolve(control)
        config = resolve(name)
        assert config == read_json(suite / 'configs' / f'{name}.json')
        assert {k for k in config if config[k] != base[k]} - metadata == {'online_warmup_epochs'}
        assert config['online_warmup_epochs'] == 23 and config['gpu'] == gpu
        assert config['online_feature_model'] == feature and config['online_target_update_rate'] == .5
        assert [e for e in range(100) if refresh_due(e, 23, config['online_refresh_interval'], 0)] == list(range(23, 100, 10))
    a, b = [resolve(p[0]) for p in pairs]
    assert {k for k in a if a[k] != b[k]} - metadata == {'online_feature_model'}
    verify_standard_confidence()
    atomic_json(suite / 'verification.json', dict(passed=True,
        scope='paired_first_refresh_timing_and_unchanged_training_source',
        unchanged_python_sources=unchanged, training_algorithm_unchanged=True,
        standard_decoder_unchanged=True, gpu_training_smoke_repeated=False,
        direct_controls={p[0]: p[1] for p in pairs}, refresh_epochs=list(range(23, 100, 10))))
    print('WARM23_VERIFICATION_PASSED', flush=True)
