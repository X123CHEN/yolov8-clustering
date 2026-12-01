"""Check warmup parity, full-source soft updates, teacher state, and evaluation continuity."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from utils.comparison_training import atomic_json
from new_experiments.stage3_soft_online.verify import compare_tensors
from new_experiments.stage3_original_d_ema.latent_domain import (
    EXPERIMENTS, StyleTeacher, soft_center_step, temperature_from, membership, distances,
    TEACHER_DECAY)
from new_experiments.stage3_original_d_ema.workflow import STAGE2, PROTOCOL_KEYS, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, required=True)
    args = parser.parse_args()
    suite = args.suite.resolve()
    checks = suite / 'checks'
    entry = suite / 'source_snapshot/run_original_d.py'
    result = dict(passed=False)
    atomic_json(suite / 'verification.json', result)

    def launch(name, gpu, refreshed):
        label = 'refresh' if refreshed else 'warmup'
        output = checks / label
        output.mkdir(exist_ok=True)
        command = [sys.executable, '-u', str(entry), 'new_experiments.stage3_original_d_ema.training',
                   '--experiment', name, '--results_path', str(output), '--epochs', '100', '--seed', '11',
                   '--batch_size', '12', '--num_workers', '8', '--smoke_steps', '3']
        if refreshed:
            command += ['--smoke_refresh']
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                   OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MPLBACKEND='Agg',
                   CUBLAS_WORKSPACE_CONFIG=':4096:8')
        log = (output / f'{name}.log').open('wb')
        print('CHECK_LAUNCH', label, name, 'GPU', gpu, flush=True)
        return name, output, subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT), log

    def finish(jobs):
        errors = []
        for name, output, process, log in jobs:
            code = process.wait()
            log.close()
            if code:
                errors.append(str(output / f'{name}.log'))
            else:
                print('CHECK_COMPLETE', str(output / name), flush=True)
        if errors:
            raise RuntimeError('Execution checks failed: ' + ', '.join(errors))

    # Isolating the first three steps detects changes introduced by teacher construction/update
    # before the teacher is allowed to supply any domain supervision.
    names = tuple(EXPERIMENTS)
    finish([launch(name, gpu, False) for gpu, name in enumerate(names)])
    states = [torch.load(checks / 'warmup' / name / 'training_state.pt', map_location='cpu') for name in names]
    for key in ('model', 'ema', 'ema_updates', 'optimizer', 'discriminators', 'critic_optimizers',
                'global_step', 'best_val_loss', 'torch_rng', 'cuda_rng', 'numpy_rng', 'python_rng'):
        compare_tensors(states[0][key], states[1][key], 'warmup.' + key)
    for name, state in zip(names, states):
        assert state['global_step'] == 3
        c = state['config']
        assert c['unique_train_images'] == 12742 and c['steps_per_epoch'] == 1062
        assert c['teacher_parameters'] > 0 if name.startswith('F_') else c['teacher_parameters'] == 0
        assert c['deterministic_algorithms'] and not c['cudnn_benchmark']
        assert c['cublas_workspace_config'] == ':4096:8'
        reference = read_json(STAGE2 / 'run_config.json')
        for field in ('seed', 'epochs', 'total_batch_size', 'train_appearances', 'unique_train_images',
                      'steps_per_epoch', 'train_sha256', 'val_sha256', 'initial_weights', 'initial_sha256',
                      'optimizer', 'momentum', 'weight_decay', 'fitted_lr', 'min_lr', 'scheduler',
                      'critic_optimizer', 'critic_lr', 'critic_betas', 'input_shape', 'fp16',
                      'mosaic', 'mixup', 'fft', 'mixstyle', 'triplet_weight', 'triplet_features',
                      'triplet_inter_margin', 'triplet_intra_margin', 'triplet_intra_weight',
                      'triplet_reduction', 'triplet_mining', 'grl_schedule', 'alpha_domain',
                      'best_criterion', 'val_loss_reduction', 'trainable_parameters'):
            assert c[field] == reference[field], field
    # Check the teacher is the per-step EMA of the actual intermediate student states.
    # Teacher update identity is also exercised directly on a small parameter and BN buffer.
    small = torch.nn.Module()
    small.backbone = torch.nn.Module()
    for name in ('stem', 'dark2', 'dark3'):
        small.backbone.add_module(name, torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2)))
    teacher = StyleTeacher(small)
    before = {key: value.clone() for key, value in teacher.state_dict().items()}
    with torch.no_grad():
        for value in small.backbone.state_dict().values():
            value.add_(2)
    teacher.update(small)
    for key, value in teacher.state_dict().items():
        source = small.state_dict()[key]
        expected = before[key] * TEACHER_DECAY + source * (1 - TEACHER_DECAY) if value.is_floating_point() else source
        torch.testing.assert_close(value, expected, rtol=1e-6, atol=1e-7)
    assert teacher.updates == 1 and not teacher.training
    assert all(not p.requires_grad and p.grad is None for p in teacher.parameters())
    assert states[0]['cluster_teacher'] is None and states[1]['cluster_teacher_updates'] == 3
    assert any(not torch.equal(value, states[1]['model'][key])
               for key, value in states[1]['cluster_teacher'].items() if value.is_floating_point())
    result.update(warmup_exact_student_detector_ema_discriminator_optimizer_rng=True,
                  warmup_steps=3, teacher_ema_formula_and_buffers=True,
                  historical_detection_training_fields_equal=True)
    atomic_json(suite / 'verification.json', result)
    del states

    finish([launch(name, gpu, True) for gpu, name in enumerate(names)])
    modes = {}
    for name in names:
        folder = checks / 'refresh' / name
        state = torch.load(folder / 'training_state.pt', map_location='cpu')
        cache = state['latent_domain']
        features = np.load(folder / 'domain_cache/current_style_features.npy')
        with np.load(folder / 'domain_cache/epoch_000.npz') as saved:
            previous_centers = saved['previous_centers']
            distance = distances(features, previous_centers)
            weights = membership(distance, temperature_from(distance))
            proposed = weights.T @ features / weights.sum(0)[:, None]
            np.testing.assert_allclose(saved['proposed_centers'], proposed, rtol=1e-12, atol=1e-12)
            decay = .5 if name.startswith('F_') else 0.
            expected = decay * previous_centers + (1 - decay) * proposed
            if bool(saved['swapped']):
                expected = expected[::-1]
            np.testing.assert_allclose(cache['centers'], expected, rtol=1e-12, atol=1e-12)
        current_distance = distances(features, cache['centers'])
        assert cache['temperature'] == temperature_from(current_distance)
        np.testing.assert_allclose(cache['soft'], membership(current_distance, cache['temperature']), rtol=1e-6)
        np.testing.assert_allclose(cache['soft'].sum(1), 1, rtol=1e-6)
        np.testing.assert_array_equal(cache['hard'], cache['soft'].argmax(1))
        assert features.shape == (12742, 256)
        audit = json.loads((folder / 'epoch_audit.jsonl').read_text().splitlines()[-1])
        assert audit['images_seen'] == 36 and audit['validation_images'] == 13
        assert audit['discriminator_updates'] == [3] and audit['cluster_teacher_frozen']
        assert audit['gradient_checks'][-1]['fab'] > 0 and audit['gradient_checks'][-1]['domain'] > 0
        assert read_json(folder / 'completion.json')['smoke_test']
        modes[name] = dict(passed=True, full_source_images=12742, finite_losses=True,
                           current_targets_match_final_centers=True, center_ema_decay=decay,
                           teacher_updates=state['cluster_teacher_updates'])
        del state

    # Numbering must maximize overlap even when the reference IDs are reversed.
    x = np.array([[-2., 0.], [-1., 0.], [1., 0.], [2., 0.]])
    c = np.array([[-1.5, 0.], [1.5, 0.]])
    aligned = soft_center_step(x, c, np.array([1, 1, 0, 0]), 0.)
    assert aligned['swapped']
    np.testing.assert_array_equal(aligned['hard'], [1, 1, 0, 0])
    stage1 = read_json(suite / 'run_manifest.json')
    reference = read_json(STAGE2 / 'testing/evaluation_config.json')
    from new_experiments.kway_domain.evaluation import verify_standard_confidence
    verify_standard_confidence()
    for key in PROTOCOL_KEYS:
        assert stage1['historical_evaluation'][key] == reference[key]
    result.update(passed=True, modes=modes, identity_alignment=True, standard_confidence_protocol=True,
                  checkpoint_contains_teacher_and_dynamic_cluster_state=True)
    atomic_json(suite / 'verification.json', result)
    print('ALL_CHECKS_PASSED', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
