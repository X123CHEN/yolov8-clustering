"""Check S4 numerical continuity, country experts, and independent switches."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from component_config import EXPERIMENTS
from new_experiments.component_ablation.workflow import PROJECT, REFERENCE, atomic_json, read_json


def compare(a, b, path=''):
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b), path
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and np.array_equal(a, b), path
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            compare(a[key], b[key], path + '/' + str(key))
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b), path
        for index, (x, y) in enumerate(zip(a, b)):
            compare(x, y, path + '/' + str(index))
    else:
        assert a == b, path


def verify(suite):
    snapshot = suite / 'source_snapshot'
    checks = suite / 'checks'
    result = dict(passed=False, steps_per_run=20, learning_rate_horizon=100)
    atomic_json(suite / 'verification.json', result)
    mapping = {
        '00_detector_only': ('s4', '00_detector_only'),
        '01_country_multi_unique': ('country', '01_country_multi_unique'),
        '02_latent_multi_unique': ('s4', '01_latent_multi_unique'),
        '03_latent_kway_hard': ('s4', '02_latent_kway_hard'),
    }
    reference_script = checks / 'run_reference.py'
    reference_script.write_text('''from pathlib import Path
import importlib
import sys
snapshot = Path(sys.argv.pop(1))
mode = sys.argv.pop(1)
sys.path.insert(0, str(snapshot))
from new_experiments.stage3_soft_online.bootstrap import setup
setup(snapshot)
module = 'new_experiments.kway_domain.training' if mode == 'country' else 'new_experiments.component_ablation.training'
importlib.import_module(module).main()
''')

    def environment(gpu):
        return dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID',
            OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
            MPLBACKEND='Agg', CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONDONTWRITEBYTECODE='1')

    def finish(jobs):
        failures = []
        for name, process, stream in jobs:
            code = process.wait()
            stream.close()
            print('CHECK_EXIT', name, code, flush=True)
            if code:
                failures.append(name)
        if failures:
            raise RuntimeError('Execution checks failed: ' + ', '.join(failures))

    def launch(name, reference):
        config = read_json(suite / 'configs' / f'{name}.json')
        output = checks / ('reference' if reference else 'unified')
        output.mkdir(exist_ok=True)
        mode, old_name = mapping[name]
        if reference:
            command = [sys.executable, '-u', str(PROJECT / 'tools/run_deterministic_parity.py'),
                str(reference_script), str(REFERENCE / 'source_snapshot'), mode,
                '--experiment', old_name]
        else:
            command = [sys.executable, '-u', str(snapshot / 'train_components.py'), '--experiment', name]
        command += ['--results_path', str(output), '--epochs', '100', '--seed', '11',
                    '--batch_size', '12', '--num_workers', '8', '--smoke_steps', '20']
        if reference and name != '00_detector_only':
            command += ['--alpha_domain', '0.014579329162945357']
        stream = (output / f'{name}.log').open('xb')
        process = subprocess.Popen(command, cwd=PROJECT, env=environment(config['gpu']), stdout=stream, stderr=subprocess.STDOUT)
        print('CHECK_START', name, 'reference' if reference else 'unified', 'GPU', config['gpu'], flush=True)
        return name, process, stream

    finish([launch(name, False) for name in EXPERIMENTS])
    initial = torch.load(checks / 'unified/00_detector_only/initial_student.pt', map_location='cpu')
    modes = {}
    first_losses = []
    for name in EXPERIMENTS:
        folder = checks / 'unified' / name
        compare(initial, torch.load(folder / 'initial_student.pt', map_location='cpu'), name + '/initial')
        state = torch.load(folder / 'training_state.pt', map_location='cpu')
        config = state['config']
        audit = json.loads((folder / 'epoch_audit.jsonl').read_text().splitlines()[-1])
        assert state['global_step'] == 20 and audit['images_seen'] == 240 and audit['validation_images'] == 13
        assert config['steps_per_epoch'] == 1062 and config['unique_train_images'] == 12742
        assert config['deterministic_algorithms'] and config['cudnn_deterministic'] and not config['cudnn_benchmark']
        assert config['cublas_workspace_config'] == ':4096:8'
        records = []
        for line in (checks / 'unified' / f'{name}.log').read_text().splitlines():
            token = '{"epoch": 1, "step": 1,'
            if token in line:
                records.append(json.loads(line[line.index(token):]))
        first_losses.append(records[0]['detection'])
        if name == '00_detector_only':
            assert config['experts'] == [] and state['discriminators'] == [] and state['critic_optimizers'] == []
            assert audit['valid_triplet_anchors'] == 0 and audit['discriminator_updates'] == []
            assert all(row['fab'] == 0 and row['domain'] == 0 for row in audit['gradient_checks'])
            assert records[0]['total'] == records[0]['detection']
        else:
            heads = 3 if name == '01_country_multi_unique' else (2 if name == '02_latent_multi_unique' else 1)
            assert config['discriminators'] == heads and audit['discriminator_updates'] == [20] * heads
            assert audit['valid_triplet_anchors'] > 0 and audit['experts_frozen']
            assert audit['gradient_checks'][-1]['fab'] > 0 and audit['gradient_checks'][-1]['domain'] > 0
            assert len(config['experts']) == (0 if heads == 1 else heads)
        modes[name] = dict(passed=True, domains=config['domains'], experts=len(config['experts']),
            discriminators=config['discriminators'], steps=20, identical_initial_student=True,
            peak_memory_gib=audit['peak_mem_GB'])
        del state
    assert len(set(first_losses)) == 1
    del initial
    finish([launch(name, True) for name in EXPERIMENTS])
    fields = ('model', 'ema', 'ema_updates', 'optimizer', 'discriminators', 'critic_optimizers',
              'best_val_loss', 'torch_rng', 'cuda_rng', 'numpy_rng', 'python_rng', 'global_step')
    for name in EXPERIMENTS:
        a = torch.load(checks / 'unified' / name / 'training_state.pt', map_location='cpu')
        b = torch.load(checks / 'reference' / mapping[name][1] / 'training_state.pt', map_location='cpu')
        for key in fields:
            compare(a[key], b[key], name + '/' + key)
        modes[name]['reference_20_step_state_exact'] = True
        del a, b
    result.update(modes=modes, shared_first_detection_loss=first_losses[0],
        all_four_initial_students_exact=True, s4_and_country_reference_state_exact=True)
    atomic_json(suite / 'verification.json', result)

    switch_script = checks / 'run_switch.py'
    switch_script.write_text('''from pathlib import Path
import runpy
import sys
snapshot = Path(sys.argv.pop(1))
mode = sys.argv.pop(1)
sys.path.insert(0, str(snapshot))
import component_config
config = component_config.EXPERIMENTS['02_latent_multi_unique']
if mode == 'adv_only':
    config['fab'] = False
else:
    config['adversary'] = 'none'
    config['adversarial_weight'] = 0.0
sys.argv = [str(snapshot / 'train_components.py')] + sys.argv[1:]
runpy.run_path(str(snapshot / 'train_components.py'), run_name='__main__')
''')
    jobs = []
    for gpu, mode in enumerate(('adv_only', 'fab_only')):
        output = checks / mode
        output.mkdir()
        stream = (output / 'training.log').open('xb')
        command = [sys.executable, '-u', str(switch_script), str(snapshot), mode,
            '--experiment', '02_latent_multi_unique', '--results_path', str(output),
            '--smoke_steps', '3']
        jobs.append((mode, subprocess.Popen(command, cwd=PROJECT, env=environment(gpu), stdout=stream, stderr=subprocess.STDOUT), stream))
    finish(jobs)
    for mode in ('adv_only', 'fab_only'):
        folder = checks / mode / '02_latent_multi_unique'
        state = torch.load(folder / 'training_state.pt', map_location='cpu')
        audit = json.loads((folder / 'epoch_audit.jsonl').read_text().splitlines()[-1])
        if mode == 'adv_only':
            assert not state['config']['triplet_enabled'] and audit['valid_triplet_anchors'] == 0
            assert all(row['fab'] == 0 for row in audit['gradient_checks'])
            assert audit['gradient_checks'][-1]['domain'] > 0 and len(state['discriminators']) == 2
        else:
            assert state['discriminators'] == [] and state['critic_optimizers'] == []
            assert all(row['domain'] == 0 for row in audit['gradient_checks'])
            assert audit['gradient_checks'][-1]['fab'] > 0
        del state

    evaluation_output = checks / 'standard_evaluation'
    command = [sys.executable, '-u', '-m', 'new_experiments.component_ablation.evaluate',
        '--weights', str(checks / 'unified/00_detector_only/best_epoch_weights.pth'),
        '--output', str(evaluation_output), '--experiment', '00_detector_only', '--seed', '11', '--limit', '1']
    stream = (checks / 'standard_evaluation.log').open('xb')
    finish([('standard_evaluation', subprocess.Popen(command, cwd=snapshot, env=environment(0), stdout=stream, stderr=subprocess.STDOUT), stream)])
    actual = read_json(evaluation_output / 'evaluation_config.json')
    historical = read_json(suite / 'run_manifest.json')['historical_evaluation']
    from new_experiments.component_ablation.workflow import PROTOCOL_KEYS
    assert all(actual[key] == historical[key] for key in PROTOCOL_KEYS)
    assert read_json(evaluation_output / 'completion.json')['images'] == 7
    result.update(passed=True, independent_fab_and_adversary_switches=True,
                  standard_decoder_and_protocol_verified=True)
    atomic_json(suite / 'verification.json', result)
    print('ALL_CHECKS_PASSED', json.dumps(result, ensure_ascii=False), flush=True)
