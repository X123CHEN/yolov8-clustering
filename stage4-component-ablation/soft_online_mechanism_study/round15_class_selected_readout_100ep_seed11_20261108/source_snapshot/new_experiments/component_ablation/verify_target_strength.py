"""Verify scalar refinements of the exercised Student online training path."""
import filecmp
import numpy as np
from component_config import resolve
from new_experiments.component_ablation.workflow import atomic_json, read_json


def verify(suite):
    previous = suite.parent / 'round08_ema_schedule_100ep_seed11_20261031'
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
    baseline = resolve('T15_soft_online_dynamic_warm25')
    metadata = {'experiment', 'title', 'gpu', 'change_summary', 'hypothesis'}
    from new_experiments.component_ablation.latent_domain import refresh_due, update_soft_targets
    from new_experiments.component_ablation.evaluation import verify_standard_confidence
    changes = [
        ('T19_soft_online_dynamic_target050', 'online_target_update_rate', .5, 0),
        ('T20_soft_online_dynamic_target075', 'online_target_update_rate', .75, 1),
        ('T21_soft_online_dynamic_adv15', 'adversarial_weight', 1.5 * .014579329162945357, 2),
        ('T22_soft_online_dynamic_adv25', 'adversarial_weight', 2.5 * .014579329162945357, 3)]
    for name, parameter, value, gpu in changes:
        c = resolve(name)
        assert c == read_json(suite / 'configs' / f'{name}.json')
        assert {k for k in c if c[k] != baseline[k]} - metadata == {parameter}
        assert c[parameter] == value and c['gpu'] == gpu
        assert (c['epochs'], c['seed'], c['batch_size'], c['num_workers']) == (100, 11, 12, 8)
        assert c['online_feature_model'] == 'student' and c['temperature_mode'] == 'source_margin'
        assert [e for e in range(100) if refresh_due(e, c['online_warmup_epochs'], c['online_refresh_interval'], 0)] == list(range(25,100,10))
    source = suite.parent / 'round07_feature_stability_100ep_seed11_20261030' / 'T15_soft_online_dynamic_warm25' / 'domain_cache'
    old = np.load(source / 'epoch_000.npz')['soft']
    fresh = np.load(source / 'epoch_025.npz')['soft']
    replay = {}
    raw_drift = np.abs(fresh-old).sum(1).mean()
    for rate in (.5, .75):
        q = update_soft_targets(old, fresh, rate)
        assert q.shape == (12742, 2) and np.all(np.isfinite(q))
        assert np.all(q >= 0) and np.allclose(q.sum(1), 1, atol=1e-7)
        drift = float(np.abs(q-old).sum(1).mean())
        assert abs(drift / raw_drift - rate) < 1e-6
        replay[str(rate)] = dict(first_update_mean_l1=drift, mean_max_probability=float(q.max(1).mean()),
                                 raw_drift=float(raw_drift), scope='T15_first_refresh_target_replay_only')
    atomic_json(suite / 'diagnostics/first_refresh_replay.json', replay)
    verify_standard_confidence()
    atomic_json(suite / 'verification.json', dict(passed=True,
        scope='existing_scalar_configuration_and_unchanged_training_source',
        unchanged_python_sources=unchanged, training_algorithm_unchanged=True,
        standard_decoder_unchanged=True, gpu_training_smoke_repeated=False,
        single_parameter_differences={name: {parameter: value} for name,parameter,value,_ in changes},
        refresh_epochs_after_completed_training=list(range(25,100,10)),
        first_refresh_replay=replay))
    print('TARGET_STRENGTH_VERIFICATION_PASSED', flush=True)
