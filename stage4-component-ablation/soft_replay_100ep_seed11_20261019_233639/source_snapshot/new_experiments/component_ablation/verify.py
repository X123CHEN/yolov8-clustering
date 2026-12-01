"""Verify pure detection and exact three-step continuity with archived methods."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from new_experiments.component_ablation.workflow import (
    JOBS, PROJECT, HISTORY, PROTOCOL_KEYS, atomic_json, read_json)
from new_experiments.stage3_soft_online.verify import compare_tensors


REFERENCE_RUNNER = '''from pathlib import Path
import importlib
import sys
from new_experiments.stage3_soft_online.bootstrap import setup
setup(Path(__file__).resolve().parents[1] / 'source_snapshot')
mode = sys.argv.pop(1)
if mode == 'detector':
    import utils.comparison_training as training
    training.EXPERIMENTS['baseline'] = ('latent', True, False)
    training.main()
else:
    module = ('new_experiments.stage3_soft_online.training' if mode == 'soft'
              else 'new_experiments.kway_domain.training')
    importlib.import_module(module).main()
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, required=True)
    args = parser.parse_args()
    suite = args.suite.resolve()
    snapshot, checks = suite / 'source_snapshot', suite / 'checks'
    result = dict(passed=False, seed=11, retained_schedule_epochs=100, steps_per_run=3)
    atomic_json(suite / 'verification.json', result)
    (checks / 'reference_modes.py').write_text(REFERENCE_RUNNER)
    entry = snapshot / 'run_components.py'
    mapping = {
        '00_detector_only': ('detector', 'baseline'),
        '01_latent_multi_unique': ('multi', '02_latent_multi_unique'),
        '02_latent_kway_hard': ('hard', '04_latent_kway_unique'),
        '03_latent_kway_soft_fixed': ('soft', 'B_soft_fixed'),
    }

    def launch(name, reference):
        gpu = JOBS[name][0]
        output = checks / ('reference' if reference else 'unified')
        output.mkdir(exist_ok=True)
        mode, old_name = mapping[name]
        if reference:
            command = [sys.executable, '-u', str(snapshot / 'run_reference_deterministic.py'),
                       str(checks / 'reference_modes.py'), mode, '--experiment', old_name]
        else:
            command = [sys.executable, '-u', str(entry), 'new_experiments.component_ablation.training',
                       '--experiment', name]
        command += ['--results_path', str(output), '--epochs', '100', '--seed', '11',
                    '--batch_size', '12', '--num_workers', '8', '--smoke_steps', '3']
        if mode != 'detector':
            command += ['--alpha_domain', '0.014579329162945357']
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                   OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                   MPLBACKEND='Agg', CUBLAS_WORKSPACE_CONFIG=':4096:8')
        log = (output / f'{name}.log').open('wb')
        print('CHECK_START', name, 'reference' if reference else 'unified', 'GPU', gpu, flush=True)
        return name, subprocess.Popen(command, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT), log

    def finish(jobs):
        failures = []
        for name, process, log in jobs:
            code = process.wait()
            log.close()
            if code:
                failures.append(name)
            print('CHECK_EXIT', name, code, flush=True)
        if failures:
            raise RuntimeError('Source-batch execution failed: ' + ', '.join(failures))

    names = list(JOBS)
    finish([launch(name, False) for name in names])
    initial = torch.load(checks / 'unified' / names[0] / 'initial_student.pt', map_location='cpu')
    modes = {}
    for name in names:
        folder = checks / 'unified' / name
        compare_tensors(initial, torch.load(folder / 'initial_student.pt', map_location='cpu'), 'initial.' + name)
        state = torch.load(folder / 'training_state.pt', map_location='cpu')
        c = state['config']
        audit = json.loads((folder / 'epoch_audit.jsonl').read_text().splitlines()[-1])
        assert state['global_step'] == 3 and audit['images_seen'] == 36 and audit['validation_images'] == 13
        assert c['steps_per_epoch'] == 1062 and c['unique_train_images'] == 12742
        assert c['deterministic_algorithms'] and c['cudnn_deterministic'] and not c['cudnn_benchmark']
        assert c['cublas_workspace_config'] == ':4096:8'
        assert audit['gradient_checks'][-1]['detection'] > 0
        if name == '00_detector_only':
            assert not c['triplet_enabled'] and c['triplet_weight'] == 0 and c['adversarial_weight'] == 0
            assert c['experts'] == [] and state['discriminators'] == [] and state['critic_optimizers'] == []
            assert audit['valid_triplet_anchors'] == 0 and audit['discriminator_updates'] == []
            assert all(r['fab'] == 0 and r['domain'] == 0 for r in audit['gradient_checks'])
            records = [json.loads(line[line.index('{'):]) for line in (checks / 'unified' / f'{name}.log').read_text().splitlines()
                       if '"epoch": 1, "step": 1,' in line]
            assert records[0]['total'] == records[0]['detection']
        else:
            assert audit['valid_triplet_anchors'] > 0 and audit['experts_frozen']
            assert audit['gradient_checks'][-1]['fab'] > 0 and audit['gradient_checks'][-1]['domain'] > 0
            expected_heads = 2 if 'multi' in name else 1
            assert c['discriminators'] == expected_heads
            assert audit['discriminator_updates'] == [3] * expected_heads
        modes[name] = dict(passed=True, gpu=JOBS[name][0], identical_initial_student=True,
                           detection_gradient=True, triplet_enabled=c['triplet_enabled'],
                           head_count=c['discriminators'], experts=len(c['experts']),
                           peak_memory_gib=audit['peak_mem_GB'])
        del state
    del initial
    result.update(modes=modes, pure_detection_verified=True, four_initial_students_exact=True)
    atomic_json(suite / 'verification.json', result)

    finish([launch(name, True) for name in names])
    fields = ('model', 'ema', 'ema_updates', 'optimizer', 'discriminators', 'critic_optimizers',
              'best_val_loss', 'torch_rng', 'cuda_rng', 'numpy_rng', 'python_rng')
    for name in names:
        unified = torch.load(checks / 'unified' / name / 'training_state.pt', map_location='cpu')
        reference = torch.load(checks / 'reference' / mapping[name][1] / 'training_state.pt', map_location='cpu')
        for field in fields:
            compare_tensors(unified[field], reference[field], name + '.' + field)
        modes[name]['historical_three_step_state_exact'] = True
        del unified, reference
    # Verify the frozen dependencies and final decoder, rather than re-running target inference.
    shared = ['nets/yolo.py', 'nets/backbone.py', 'nets/yolo_training.py', 'nets/maddg.py',
              'utils/comparison_training.py', 'utils/dataloader.py', 'utils/utils.py',
              'new_experiments/kway_domain/discriminator.py', 'utils/latent_adversarial.py',
              'new_experiments/kway_domain/evaluation.py', 'utils/comparison_evaluation.py', 'standard_utils_bbox.py']
    assert all((snapshot / f).read_bytes() == (HISTORY / 'source_snapshot' / f).read_bytes() for f in shared)
    from new_experiments.kway_domain.evaluation import verify_standard_confidence
    verify_standard_confidence()
    actual = read_json(suite / 'run_manifest.json')['historical_evaluation']
    historical = read_json(PROJECT / 'stage1-latent-domain/test_comparison_standard_conf_20261006_201514/latent_unique/evaluation_config.json')
    assert all(actual[k] == historical[k] for k in PROTOCOL_KEYS)
    soft = torch.load(checks / 'unified/03_latent_kway_soft_fixed/training_state.pt', map_location='cpu')['latent_domain']
    assert soft['temperature'] == 111.03002952565828
    assert soft['last_refresh_epoch'] == 0 and soft['total_refresh_time_s'] == 0
    np.testing.assert_array_equal(soft['hard'], soft['soft'].argmax(1))
    result.update(passed=True, modes=modes, historical_three_step_parity_all_four=True,
                  shared_detection_fab_and_evaluation_sources_identical=True,
                  standard_confidence_verified=True, soft_fixed_cache_verified=True)
    atomic_json(suite / 'verification.json', result)
    print('ALL_CHECKS_PASSED', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
