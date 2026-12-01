"""Check default numerical continuity and the four tuning configurations."""
import filecmp
import json
import os
import subprocess
import sys

import numpy as np
import torch

from component_config import EXPERIMENT_GROUPS, resolve
from new_experiments.component_ablation.verify import compare
from new_experiments.component_ablation.workflow import (
    TUNING_REFERENCE, atomic_json, read_json)

FIELDS = ('model', 'ema', 'ema_updates', 'optimizer', 'discriminators',
          'critic_optimizers', 'best_val_loss', 'torch_rng', 'cuda_rng',
          'numpy_rng', 'python_rng', 'global_step')


def verify_strength(suite):
    """Verify scalar-only candidates against the exercised first-round trainer."""
    reference_suite = suite.parent / 'round01_100ep_seed11_20261024'
    assert read_json(reference_suite / 'verification.json')['passed']
    assert read_json(reference_suite / 'T02_soft_fixed_adv2/testing/completion.json')['images'] == 9433
    reference, snapshot = reference_suite / 'source_snapshot', suite / 'source_snapshot'
    changed_metadata = {'component_config.py',
        'new_experiments/component_ablation/workflow.py',
        'new_experiments/component_ablation/tuning.py',
        'new_experiments/component_ablation/verify_tuning.py'}
    unchanged = []
    for old in sorted(reference.rglob('*.py')):
        rel = str(old.relative_to(reference))
        if rel not in changed_metadata:
            assert filecmp.cmp(old, snapshot / rel, shallow=False), rel
            unchanged.append(rel)
    allowed = {'experiment', 'title', 'gpu', 'reference_experiment', 'change_summary',
               'hypothesis', 'gradient_probe_steps', 'primary_metric', 'adversarial_weight', 'temperature_multiplier'}
    plans = {
        'soft_online_tuning_strength': [('T05_hard_fixed_adv2', 'A_hard_fixed', 2, 0.5),
                                        ('T06_soft_fixed_adv3', 'B_soft_fixed', 3, 0.5)],
        'soft_online_tuning_local': [('T07_soft_fixed_adv15', 'B_soft_fixed', 1.5, 0.5),
                                     ('T08_soft_fixed_adv25', 'B_soft_fixed', 2.5, 0.5)],
        'soft_online_tuning_calibration': [('T09_soft_fixed_adv2_tau0625', 'B_soft_fixed', 2, 0.625),
                                           ('T10_soft_online_adv2', 'D_soft_online', 2, 0.5)],
        'soft_online_tuning_online_schedule': [('T11_soft_online_adv2_warm20', 'T10_soft_online_adv2', 1, 0.5),
            ('T12_soft_online_adv2_warm20_interval10', 'T10_soft_online_adv2', 1, 0.5)],
    }
    group = read_json(suite / 'run_manifest.json')['experiment_group']
    online_schedule = group == 'soft_online_tuning_online_schedule'
    if online_schedule:
        allowed |= {'online_warmup_epochs', 'online_refresh_interval'}
    candidates = plans[group]
    for name, base, factor, temperature_multiplier in candidates:
        config, baseline = resolve(name), resolve(base)
        assert config == read_json(suite / 'configs' / f'{name}.json')
        assert all(config[key] == value for key, value in baseline.items() if key not in allowed)
        assert config['adversarial_weight'] == baseline['adversarial_weight'] * factor
        assert config['temperature_multiplier'] == temperature_multiplier
        assert config['gpu'] in ((2, 3) if online_schedule else (4, 5))
        assert config['gradient_probe_steps'] == [0, 265, 531, 796]
        assert (config['epochs'], config['seed'], config['batch_size']) == (100, 11, 12)
    from new_experiments.component_ablation.evaluation import verify_standard_confidence
    verify_standard_confidence()
    result = dict(passed=True, scope='scalar_configuration_and_exercised_training_source',
        reference_verification=str(reference_suite / 'verification.json'),
        unchanged_python_sources=unchanged, parameter_factors={name: factor for name, _, factor, _ in candidates},
        temperature_multipliers={name: temperature for name, _, _, temperature in candidates},
        training_algorithm_unchanged=True, standard_decoder_unchanged=True,
        gpu_training_smoke_repeated=False)
    if online_schedule:
        from new_experiments.component_ablation.latent_domain import refresh_due
        schedules = {}
        for name, interval, gpu in [('T11_soft_online_adv2_warm20', 5, 2),
                                   ('T12_soft_online_adv2_warm20_interval10', 10, 3)]:
            config = resolve(name)
            assert config['online_warmup_epochs'] == 20 and config['online_refresh_interval'] == interval
            assert config['gpu'] == gpu and config['online_clustering'] and config['soft_assignment']
            epochs = [e for e in range(config['epochs']) if refresh_due(e, 20, interval, 0)]
            assert epochs == list(range(20, 100, interval))
            assert not any(refresh_due(e, 20, interval, e) for e in epochs)
            schedules[name] = epochs
        result['refresh_epochs_after_completed_training'] = schedules
    atomic_json(suite / 'verification.json', result)
    print('SCALAR_VERIFICATION_PASSED', flush=True)


def verify(suite):
    snapshot, checks = suite / 'source_snapshot', suite / 'checks'
    reference = TUNING_REFERENCE / 'source_snapshot'
    result = dict(passed=False, steps_per_run=4, learning_rate_horizon=100)
    atomic_json(suite / 'verification.json', result)
    unchanged = []
    for directory in ('nets', 'utils'):
        for old in sorted((reference / directory).rglob('*.py')):
            rel = old.relative_to(reference)
            assert filecmp.cmp(old, snapshot / rel, shallow=False), str(rel)
            unchanged.append(str(rel))
    for relative in ('yolo.py', 'train_components.py',
        'new_experiments/component_ablation/discriminator.py',
        'new_experiments/component_ablation/evaluation.py',
        'new_experiments/component_ablation/standard_utils_bbox.py'):
        assert filecmp.cmp(reference / relative, snapshot / relative, shallow=False), relative
        unchanged.append(relative)
    result['unchanged_dependencies'] = unchanged
    for name in EXPERIMENT_GROUPS['soft_online_tuning']:
        config = resolve(name)
        assert config == read_json(suite / 'configs' / f'{name}.json')
        assert config['epochs'] == 100 and config['seed'] == 11 and config['batch_size'] == 12
        assert config['gpu'] in (4, 5) and config['fab']
    from new_experiments.component_ablation.latent_domain import refresh_due
    result['interval10_refresh_epochs'] = [e for e in range(100) if refresh_due(e, 10, 10, 0)]
    assert result['interval10_refresh_epochs'] == list(range(10, 100, 10))
    from new_experiments.component_ablation.evaluation import verify_standard_confidence
    verify_standard_confidence()
    result['standard_decoder_unchanged'] = True
    atomic_json(suite / 'verification.json', result)

    def start(label, source, name, gpu, output=None, extra=(), wrapper=None):
        folder = checks / (output or label)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID',
            OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
            MPLBACKEND='Agg', CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONDONTWRITEBYTECODE='1')
        command = [sys.executable, '-u', str(wrapper or source / 'train_components.py'),
                   '--experiment', name, '--results_path', str(folder), '--epochs', '100',
                   '--seed', '11', '--batch_size', '12', '--num_workers', '8', '--smoke_steps', '4', *extra]
        stream = (checks / f'{label}.log').open('xb')
        stream.write((repr(command) + '\n').encode()); stream.flush()
        print('CHECK_START', label, 'GPU', gpu, flush=True)
        process = subprocess.Popen(command, cwd=source, env=env, stdout=stream, stderr=subprocess.STDOUT)
        return label, process, stream

    def finish(jobs):
        failures = []
        for label, process, stream in jobs:
            code = process.wait(); stream.close()
            print('CHECK_EXIT', label, code, flush=True)
            if code:
                failures.append(label)
        if failures:
            raise RuntimeError('Failed checks: ' + ', '.join(failures))

    def state(output, name):
        return torch.load(checks / output / name / 'training_state.pt', map_location='cpu')

    def equal(left, right, label):
        for key in FIELDS:
            compare(left[key], right[key], label + '/' + key)

    finish([start('reference_soft', reference, 'B_soft_fixed', 4),
            start('reference_hard', reference, 'A_hard_fixed', 5)])
    finish([start('default_soft', snapshot, 'B_soft_fixed', 4),
            start('default_hard', snapshot, 'A_hard_fixed', 5)])
    for mode, name in [('soft', 'B_soft_fixed'), ('hard', 'A_hard_fixed')]:
        equal(state('reference_' + mode, name), state('default_' + mode, name), mode)
    result['default_hard_soft_4_step_state_exact'] = True
    atomic_json(suite / 'verification.json', result)

    first, second = EXPERIMENT_GROUPS['soft_online_tuning'][:2]
    finish([start('candidate_tau', snapshot, first, 4), start('candidate_adv', snapshot, second, 5)])
    a, b = state('candidate_tau', first), state('candidate_adv', second)
    assert a['config']['temperature'] == 55.51501476282914
    assert b['config']['temperature'] == 111.03002952565828
    assert b['config']['alpha_domain'] == 2 * resolve('B_soft_fixed')['adversarial_weight']
    for st in (a, b):
        q = st['latent_domain']['soft']
        np.testing.assert_allclose(q.sum(1), 1., atol=1e-7)
        assert np.isfinite(q).all() and np.all(q >= 0)
        assert st['config']['unique_train_images'] == 12742 and st['config']['steps_per_epoch'] == 1062
    result['candidate_tau_mean_pmax'] = float(a['latent_domain']['soft'].max(1).mean())
    result['candidate_adv_mean_pmax'] = float(b['latent_domain']['soft'].max(1).mean())
    initial = torch.load(checks / 'default_soft/B_soft_fixed/initial_student.pt', map_location='cpu')
    for output, name in [('candidate_tau', first), ('candidate_adv', second)]:
        compare(initial, torch.load(checks / output / name / 'initial_student.pt', map_location='cpu'), name + '/initial')
    del a, b, initial
    result['first_round_candidates_checked'] = True
    atomic_json(suite / 'verification.json', result)

    boundary = checks / 'run_dynamic_boundary.py'
    boundary.write_text('''import sys
import runpy
from pathlib import Path
snapshot = Path(__file__).resolve().parents[1] / 'source_snapshot'
sys.path.insert(0, str(snapshot))
import component_config
component_config.EXPERIMENTS['T04_soft_online_dynamic_tau']['online_warmup_epochs'] = 1
runpy.run_path(str(snapshot / 'train_components.py'), run_name='__main__')
''')
    dynamic = 'T04_soft_online_dynamic_tau'
    finish([start('dynamic_partial', snapshot, dynamic, 4, extra=('--smoke_epochs', '2'), wrapper=boundary),
            start('dynamic_full', snapshot, dynamic, 5, extra=('--smoke_epochs', '3'), wrapper=boundary)])
    finish([start('dynamic_resume', snapshot, dynamic, 4, output='dynamic_partial',
                  extra=('--smoke_epochs', '3', '--resume'), wrapper=boundary),
            start('candidate_interval', snapshot, 'T03_hard_online_interval10', 5)])
    left, right = state('dynamic_partial', dynamic), state('dynamic_full', dynamic)
    equal(left, right, 'dynamic_resume')
    for key in ('centers', 'temperature', 'hard', 'soft', 'last_refresh_epoch'):
        compare(left['latent_domain'][key], right['latent_domain'][key], 'cache/' + key)
    for output in ('dynamic_partial', 'dynamic_full'):
        folder = checks / output / dynamic / 'domain_cache'
        rows = [json.loads(line) for line in (folder / 'refresh_metrics.jsonl').read_text().splitlines()]
        assert len(rows) == 1 and rows[0]['completed_epochs'] == 1
        assert rows[0]['source_images'] == 12742
        assert abs(rows[0]['median_margin_over_temperature'] - 2.) < 1e-12
        cache = np.load(folder / 'epoch_001.npz')
        expected = .5 * np.median(np.abs(cache['distances'][:, 0] - cache['distances'][:, 1]))
        assert float(cache['temperature']) == expected
    result.update(dynamic_full_source_refresh=True, dynamic_temperature_formula=True,
                  dynamic_resume_state_exact=True, passed=True)
    atomic_json(suite / 'verification.json', result)
    print('TUNING_VERIFICATION_PASSED', flush=True)
