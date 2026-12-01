"""Check numerical parity, source-only refresh, checkpoint continuation and evaluation."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from new_experiments.component_ablation.verify import compare
from new_experiments.component_ablation.workflow import (
    PROJECT, REFERENCE, PROTOCOL_KEYS, atomic_json, read_json)

FIELDS = ('model', 'ema', 'ema_updates', 'optimizer', 'discriminators',
          'critic_optimizers', 'best_val_loss', 'torch_rng', 'cuda_rng',
          'numpy_rng', 'python_rng', 'global_step')


def verify(suite):
    snapshot = suite / 'source_snapshot'
    checks = suite / 'checks'
    gpu_left = read_json(suite / 'configs/B_soft_fixed.json')['gpu']
    gpu_right = read_json(suite / 'configs/C_hard_online.json')['gpu']
    result = dict(passed=False, steps_per_run=20, learning_rate_horizon=100)
    atomic_json(suite / 'verification.json', result)

    def env(gpu):
        return dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                    OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                    MPLBACKEND='Agg', CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONDONTWRITEBYTECODE='1')

    def start(label, command, gpu, cwd=snapshot):
        stream = (checks / f'{label}.log').open('xb')
        print('CHECK_START', label, 'GPU', gpu, flush=True)
        return label, subprocess.Popen(command, cwd=cwd, env=env(gpu), stdout=stream, stderr=subprocess.STDOUT), stream

    def finish(jobs):
        failures = []
        for label, process, stream in jobs:
            code = process.wait()
            stream.close()
            print('CHECK_EXIT', label, code, flush=True)
            if code:
                failures.append(label)
        if failures:
            raise RuntimeError('Failed checks: ' + ', '.join(failures))

    def train(name, output, steps=20, extra=(), wrapper=None):
        command = [sys.executable, '-u']
        if wrapper:
            command += [str(wrapper), str(snapshot)]
        else:
            command += [str(snapshot / 'train_components.py')]
        return command + ['--experiment', name, '--results_path', str(checks / output),
                          '--epochs', '100', '--seed', '11', '--batch_size', '12',
                          '--num_workers', '8', '--smoke_steps', str(steps), *extra]

    def state(output, name):
        return torch.load(checks / output / name / 'training_state.pt', map_location='cpu')

    def equal_states(a, b, label):
        for key in FIELDS:
            compare(a[key], b[key], label + '/' + key)

    from new_experiments.component_ablation.bootstrap import setup
    setup(snapshot)
    from new_experiments.component_ablation.latent_domain import soft_domain_loss, refresh_due
    from new_experiments.component_ablation.discriminator import hard_domain_loss
    logits = torch.tensor([[1.2, -0.3], [-0.4, 0.9]], dtype=torch.float64, requires_grad=True)
    hard = torch.tensor([0, 1])
    target = torch.nn.functional.one_hot(hard, 2).to(torch.float64).requires_grad_(True)
    loss_hard, _ = hard_domain_loss(torch.nn.Identity(), logits, hard, 0.4)
    loss_soft, _ = soft_domain_loss(torch.nn.Identity(), logits, target, 0.4)
    torch.testing.assert_close(loss_hard, loss_soft, atol=1e-14, rtol=0)
    gh = torch.autograd.grad(loss_hard, logits)[0]
    gs, gt = torch.autograd.grad(loss_soft, (logits, target), allow_unused=True)
    torch.testing.assert_close(gh, gs, atol=1e-14, rtol=0)
    assert gt is None
    due = [epoch for epoch in range(100) if refresh_due(epoch, 10, 5, 0)]
    assert due == list(range(10, 100, 5)) and len(due) == 18
    assert not refresh_due(10, 10, 5, 10)
    result.update(onehot_loss_and_gradient_equivalence=True, soft_target_stopgrad=True,
                  formal_refresh_epochs=due)
    atomic_json(suite / 'verification.json', result)

    finish([start('A_warmup', train('A_hard_fixed', 'warmup'), gpu_left),
            start('B_warmup', train('B_soft_fixed', 'warmup'), gpu_right)])
    finish([start('C_warmup', train('C_hard_online', 'warmup'), gpu_left),
            start('D_warmup', train('D_soft_online', 'warmup'), gpu_right)])
    names = ('A_hard_fixed', 'B_soft_fixed', 'C_hard_online', 'D_soft_online')
    first = torch.load(checks / 'warmup/A_hard_fixed/initial_student.pt', map_location='cpu')
    for name in names:
        folder = checks / 'warmup' / name
        compare(first, torch.load(folder / 'initial_student.pt', map_location='cpu'), name + '/initial')
        st = state('warmup', name)
        config = st['config']
        audit = json.loads((folder / 'epoch_audit.jsonl').read_text().splitlines()[-1])
        assert st['global_step'] == 20 and audit['images_seen'] == 240
        assert config['unique_train_images'] == 12742 and config['steps_per_epoch'] == 1062
        assert config['triplet_grouping'] == 'latent' and config['triplet_weight'] == 0.3
        assert config['deterministic_algorithms'] and not config['cudnn_benchmark']
        assert config['experts'] == [] and len(st['discriminators']) == 1
        assert not (folder / 'domain_cache/refresh_metrics.jsonl').exists()
        if st['latent_domain'] is not None:
            q = st['latent_domain']['soft']
            assert np.isfinite(q).all() and np.all(q >= 0)
            np.testing.assert_allclose(q.sum(1), 1., atol=1e-7)
            assert st['latent_domain']['temperature'] == 111.03002952565828
        del st
    del first
    for a, b in [('A_hard_fixed', 'C_hard_online'), ('B_soft_fixed', 'D_soft_online')]:
        equal_states(state('warmup', a), state('warmup', b), a + '/' + b)
    result.update(initial_students_exact=True, online_disabled_until_refresh_exact=True)
    atomic_json(suite / 'verification.json', result)

    reference_script = checks / 'run_reference.py'
    reference_script.write_text('''from pathlib import Path
import sys
snapshot = Path(sys.argv.pop(1))
sys.path.insert(0, str(snapshot))
from new_experiments.stage3_soft_online.bootstrap import setup
setup(snapshot)
from new_experiments.component_ablation.training import main
main()
''')
    jobs = []
    mapping = [('A_hard_fixed', '02_latent_kway_hard', gpu_left),
               ('B_soft_fixed', '03_latent_kway_soft_fixed', gpu_right)]
    for name, old, gpu in mapping:
        command = [sys.executable, '-u', str(PROJECT / 'tools/run_deterministic_parity.py'),
                   str(reference_script), str(REFERENCE / 'source_snapshot'),
                   '--experiment', old, '--results_path', str(checks / 'reference'),
                   '--epochs', '100', '--seed', '11', '--batch_size', '12',
                   '--num_workers', '8', '--smoke_steps', '20',
                   '--alpha_domain', '0.014579329162945357']
        jobs.append(start(name + '_reference', command, gpu, PROJECT))
    finish(jobs)
    for name, old, _ in mapping:
        equal_states(state('warmup', name), state('reference', old), name + '/S4')
    result.update(hard_s4_20_step_state_exact=True, soft_s4_20_step_state_exact=True)
    atomic_json(suite / 'verification.json', result)

    # A one-epoch warmup is confined to check subprocesses; formal presets remain 10/5.
    boundary = checks / 'run_boundary.py'
    boundary.write_text('''from pathlib import Path
import runpy
import sys
snapshot = Path(sys.argv.pop(1))
sys.path.insert(0, str(snapshot))
import component_config
from new_experiments.component_ablation.bootstrap import setup
setup(snapshot)
import random
import numpy as np
import torch
from new_experiments.component_ablation.verify import compare
import new_experiments.component_ablation.latent_domain as latent
extract = latent.extract_style_features
def checked_extract(model, paths, batch_size, workers):
    before = {k: v.detach().cpu().clone() for k, v in model.backbone.state_dict().items()}
    modes = [m.training for m in model.modules()]
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
    features = extract(model, paths, batch_size, workers)
    after = {k: v.detach().cpu() for k, v in model.backbone.state_dict().items()}
    compare(before, after, 'refresh/backbone_and_bn')
    compare(modes, [m.training for m in model.modules()], 'refresh/modes')
    compare(rng, (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()), 'refresh/rng')
    assert features.shape == (12742, 256)
    print('REFRESH_EXTRACTION_STATE_PRESERVED', flush=True)
    return features
latent.extract_style_features = checked_extract
for name in ('C_hard_online', 'D_soft_online'):
    component_config.EXPERIMENTS[name]['online_warmup_epochs'] = 1
sys.argv = [str(snapshot / 'train_components.py')] + sys.argv[1:]
runpy.run_path(str(snapshot / 'train_components.py'), run_name='__main__')
''')
    online_names = ('C_hard_online', 'D_soft_online')
    finish([start(name + '_continuous', train(name, 'continuous', 3,
        ('--smoke_epochs', '3'), boundary), gpu) for name, gpu in zip(online_names, (gpu_left, gpu_right))])
    finish([start(name + '_split1', train(name, 'split', 3,
        ('--smoke_epochs', '1'), boundary), gpu) for name, gpu in zip(online_names, (gpu_left, gpu_right))])
    finish([start(name + '_split2', train(name, 'split', 3,
        ('--smoke_epochs', '2', '--resume'), boundary), gpu) for name, gpu in zip(online_names, (gpu_left, gpu_right))])
    finish([start(name + '_split3', train(name, 'split', 3,
        ('--smoke_epochs', '3', '--resume'), boundary), gpu) for name, gpu in zip(online_names, (gpu_left, gpu_right))])
    for name in online_names:
        a, b = state('continuous', name), state('split', name)
        equal_states(a, b, name + '/resume')
        for key in ('centers', 'temperature', 'hard', 'soft', 'last_refresh_epoch'):
            compare(a['latent_domain'][key], b['latent_domain'][key], name + '/cache/' + key)
        for output in ('continuous', 'split'):
            folder = checks / output / name
            refreshes = [json.loads(line) for line in (folder / 'domain_cache/refresh_metrics.jsonl').read_text().splitlines()]
            assert len(refreshes) == 1
            assert refreshes[0]['completed_epochs'] == 1 and refreshes[0]['next_training_epoch'] == 2
            assert refreshes[0]['source_images'] == 12742 and sum(refreshes[0]['cluster_sizes']) == 12742
            assert min(refreshes[0]['cluster_sizes']) > 0
        del a, b
    result.update(full_source_refresh_verified=True, refresh_preserves_rng_bn_and_modes=True, resume_before_and_after_refresh_exact=True)
    atomic_json(suite / 'verification.json', result)

    # Exercise the same standard evaluator used by all formal workers.
    output = checks / 'standard_evaluation'
    command = [sys.executable, '-u', '-m', 'new_experiments.component_ablation.evaluate',
               '--weights', str(checks / 'warmup/B_soft_fixed/best_epoch_weights.pth'),
               '--output', str(output), '--experiment', 'B_soft_fixed', '--seed', '11', '--limit', '1']
    finish([start('standard_evaluation', command, gpu_left)])
    actual = read_json(output / 'evaluation_config.json')
    historical = read_json(suite / 'run_manifest.json')['historical_evaluation']
    assert all(actual[key] == historical[key] for key in PROTOCOL_KEYS)
    assert read_json(output / 'completion.json')['images'] == 7
    result.update(passed=True, standard_decoder_and_protocol_verified=True)
    atomic_json(suite / 'verification.json', result)
    print('ALL_CHECKS_PASSED', json.dumps(result), flush=True)
