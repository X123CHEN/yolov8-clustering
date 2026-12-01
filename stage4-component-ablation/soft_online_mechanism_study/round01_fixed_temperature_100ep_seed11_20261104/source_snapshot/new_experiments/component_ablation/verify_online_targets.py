"""Verify online target updates, frozen-default continuity and checkpoint resume."""
import copy
import filecmp
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

from component_config import resolve
from new_experiments.component_ablation import latent_domain as current
from new_experiments.component_ablation.workflow import PROJECT, atomic_json, read_json


def verify(suite):
    previous = suite.parent / 'round05_online_schedule_100ep_seed11_20261029'
    reference = previous / 'source_snapshot'
    snapshot, checks = suite / 'source_snapshot', suite / 'checks'
    atomic_json(suite / 'verification.json', dict(passed=False))
    assert read_json(previous / 'diagnostics/final_verification.json')['standard_protocol_matches']
    changed = {'component_config.py', 'new_experiments/component_ablation/workflow.py',
               'new_experiments/component_ablation/tuning.py',
               'new_experiments/component_ablation/latent_domain.py',
               'new_experiments/component_ablation/training.py'}
    unchanged = []
    for old in reference.rglob('*.py'):
        relative = str(old.relative_to(reference))
        if relative not in changed:
            assert filecmp.cmp(old, snapshot / relative, shallow=False), relative
            unchanged.append(relative)
    training = (snapshot / 'new_experiments/component_ablation/training.py').read_text()
    training = training.replace(
        "initialize=not args.resume, temperature_mode=components['temperature_mode'],\n"
        "        target_update_rate=components['online_target_update_rate']) if indexed else None",
        "initialize=not args.resume, temperature_mode=components['temperature_mode']) if indexed else None")
    training = training.replace("                  online_target_update_rate=components['online_target_update_rate'],\n", '')
    training = training.replace("'refresh_interval', 'online_target_update_rate', 'smoke_steps'",
                                "'refresh_interval', 'smoke_steps'")
    assert training == (reference / 'new_experiments/component_ablation/training.py').read_text()
    names = ['T13_soft_online_adv2_warm20_interval10_dynamic_tau',
             'T14_soft_online_adv2_warm20_interval10_target025']
    baseline = resolve('T12_soft_online_adv2_warm20_interval10')
    metadata = {'experiment', 'title', 'gpu', 'change_summary', 'hypothesis'}
    for name, parameter, value, gpu in [(names[0], 'temperature_mode', 'source_margin', 2),
                                       (names[1], 'online_target_update_rate', 0.25, 3)]:
        config = resolve(name)
        assert config == read_json(suite / 'configs' / f'{name}.json')
        differences = {key for key in config if config[key] != baseline[key]} - metadata
        assert differences == {parameter} and config[parameter] == value and config['gpu'] == gpu

    spec = importlib.util.spec_from_file_location('frozen_latent', reference / 'new_experiments/component_ablation/latent_domain.py')
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    source = previous / 'T12_soft_online_adv2_warm20_interval10/domain_cache'
    paths = read_json(source / 'image_index.json')
    with np.load(source / 'epoch_000.npz', allow_pickle=False) as archive:
        initial = {key: archive[key].copy() for key in ('centers', 'hard', 'soft', 'temperature')}
    mean = np.load(PROJECT / 'stage0-latent_domain_analysis/results/scaler_mean.npy')
    scale = np.load(PROJECT / 'stage0-latent_domain_analysis/results/scaler_scale.npy')
    raw = np.load(source / 'current_style_features.npy') * scale + mean

    def cache(module, label, mode='fixed', rate=1.0):
        obj = module.DomainTargetCache.__new__(module.DomainTargetCache)
        obj.project, obj.paths, obj.folder = PROJECT, paths, checks / label
        obj.folder.mkdir()
        obj.mode, obj.update = 'soft', 'online'
        obj.temperature_multiplier, obj.temperature_mode = .5, mode
        obj.mean, obj.scale = mean.copy(), scale.copy()
        obj.centers, obj.hard, obj.soft = (initial[k].copy() for k in ('centers', 'hard', 'soft'))
        obj.temperature = float(initial['temperature'])
        obj.target_update_rate = rate
        obj.last_refresh_epoch, obj.total_refresh_time_s = 0, 0.
        return obj

    def refresh(module, obj, epoch):
        def fit(command, **kwargs):
            shutil.copy2(source / 'current_kmeans.npz', command[command.index('--output') + 1])
        with patch.object(module, 'extract_style_features', return_value=raw), patch.object(module.subprocess, 'run', side_effect=fit):
            return obj.refresh(None, epoch, 12, 8)

    def equal(left, right):
        for key in ('centers', 'hard', 'soft'):
            assert np.array_equal(getattr(left, key), getattr(right, key)), key
        assert left.temperature == right.temperature and left.last_refresh_epoch == right.last_refresh_epoch

    old, default = cache(frozen, 'frozen_default'), cache(current, 'new_default')
    refresh(frozen, old, 20); refresh(current, default, 20); equal(old, default)
    old_dynamic = cache(frozen, 'frozen_dynamic', mode='source_margin')
    dynamic = cache(current, 'new_dynamic', mode='source_margin')
    refresh(frozen, old_dynamic, 20); refresh(current, dynamic, 20); equal(old_dynamic, dynamic)
    smoothed = cache(current, 'new_smoothed', rate=.25)
    metrics = refresh(current, smoothed, 20)
    assert np.allclose(smoothed.soft.sum(1), 1., atol=2e-7) and np.all(smoothed.soft >= 0)
    assert np.array_equal(smoothed.hard, default.hard)
    assert np.allclose(smoothed.soft - initial['soft'], .25 * (default.soft - initial['soft']), atol=8e-8)
    assert abs(metrics['soft_assignment_drift'] / metrics['raw_soft_assignment_drift'] - .25) < 1e-6
    saved = copy.deepcopy(smoothed.state_dict())
    torch.save(saved, checks / 'target_state.pt')
    resumed = cache(current, 'resumed_smoothed', rate=.25)
    resumed.load_state_dict(torch.load(checks / 'target_state.pt', map_location='cpu'))
    refresh(current, smoothed, 30); refresh(current, resumed, 30); equal(smoothed, resumed)
    assert np.allclose(smoothed.soft, .5625 * initial['soft'] + .4375 * default.soft, atol=2e-7)
    indices = torch.tensor([0, 10, len(paths)-1])
    target, hard = resumed.batch(indices, torch.device('cpu'))
    assert np.array_equal(target.numpy(), resumed.soft[indices.numpy()])
    assert np.array_equal(hard.numpy(), resumed.hard[indices.numpy()])
    from new_experiments.component_ablation.evaluation import verify_standard_confidence
    verify_standard_confidence()

    print('CPU_REFRESH_AND_RESUME_CHECKS_PASSED', flush=True)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='3', CUDA_DEVICE_ORDER='PCI_BUS_ID',
        OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MPLBACKEND='Agg',
        CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONDONTWRITEBYTECODE='1')
    output = checks / 'smoothed_training'
    command = [sys.executable, '-u', str(snapshot / 'train_components.py'), '--experiment', names[1],
        '--results_path', str(output), '--epochs', '100', '--seed', '11', '--batch_size', '12',
        '--num_workers', '8', '--smoke_steps', '2', '--smoke_epochs', '1', '--smoke_refresh']
    with (checks / 'smoothed_training.log').open('xb') as log:
        subprocess.run(command, cwd=snapshot, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
    folder = output / names[1]
    with np.load(folder / 'domain_cache/epoch_000.npz', allow_pickle=False) as archive:
        fresh = current.membership(archive['distances'], float(archive['temperature'])).astype(np.float32)
        assert np.allclose(archive['soft'], .75 * initial['soft'] + .25 * fresh, atol=2e-7)
        assert float(archive['target_update_rate']) == .25
        actual_soft = archive['soft'].copy()
    state = torch.load(folder / 'training_state.pt', map_location='cpu')
    assert state['config']['online_target_update_rate'] == .25
    assert np.array_equal(state['latent_domain']['soft'], actual_soft)
    del state
    command[command.index('--smoke_epochs') + 1] = '2'
    with (checks / 'smoothed_training_resume.log').open('xb') as log:
        subprocess.run([*command, '--resume'], cwd=snapshot, env=environment,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    state = torch.load(folder / 'training_state.pt', map_location='cpu')
    assert state['epoch'] == 2 and state['global_step'] == 4
    assert np.array_equal(state['latent_domain']['soft'], actual_soft)
    atomic_json(suite / 'verification.json', dict(passed=True,
        scope='default_refresh_parity_full_source_cache_replay_smoothed_targets_and_training_resume',
        unchanged_python_sources=unchanged, trainer_changes_only_parameter_wiring=True,
        default_fixed_refresh_identical=True, default_dynamic_refresh_identical=True,
        replayed_source_samples=len(paths), cached_feature_extractor_and_kmeans_stubbed_in_cpu_replay=True,
        target_update_rate=.25, first_target_drift_ratio=metrics['soft_assignment_drift']/metrics['raw_soft_assignment_drift'],
        cached_target_resume_exact=True, full_source_gpu_smoke_refresh=True,
        gpu_smoke_device=3, smoke_training_epochs=2, smoke_optimizer_steps=4,
        checkpoint_keeps_applied_targets=True, standard_decoder_unchanged=True))
    print('ONLINE_TARGET_VERIFICATION_PASSED', flush=True)
