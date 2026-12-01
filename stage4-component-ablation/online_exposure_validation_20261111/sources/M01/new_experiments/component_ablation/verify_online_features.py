"""Check the feature-source switch and real EMA clustering after optimization."""
import filecmp
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from component_config import resolve
from new_experiments.component_ablation.workflow import atomic_json, read_json


def verify(suite):
    previous = suite.parent / 'round06_online_targets_100ep_seed11_20261030'
    reference, snapshot, checks = previous / 'source_snapshot', suite / 'source_snapshot', suite / 'checks'
    atomic_json(suite / 'verification.json', dict(passed=False))
    assert read_json(previous / 'diagnostics/final_verification.json')['standard_protocol_matches']
    changed = {'component_config.py', 'new_experiments/component_ablation/workflow.py',
               'new_experiments/component_ablation/tuning.py',
               'new_experiments/component_ablation/training.py'}
    unchanged = []
    for old in reference.rglob('*.py'):
        relative = str(old.relative_to(reference))
        if relative not in changed:
            assert filecmp.cmp(old, snapshot / relative, shallow=False), relative
            unchanged.append(relative)
    training = (snapshot / 'new_experiments/component_ablation/training.py').read_text()
    training = training.replace("                  online_feature_model=components['online_feature_model'],\n", '')
    training = training.replace(
        "online_student=('detection_ema_student' if components['online_feature_model'] == 'ema'\n"
        "                                  else 'current_non_ema_student') if online else None,",
        "online_student='current_non_ema_student' if online else None,")
    training = training.replace("'online_target_update_rate', 'online_feature_model', 'smoke_steps'",
                                "'online_target_update_rate', 'smoke_steps'")
    training = training.replace(
        "            feature_model = ema.ema if components['online_feature_model'] == 'ema' else model\n"
        "            refresh_time = cache.refresh(feature_model, epoch, args.batch_size, args.num_workers)['refresh_time_s']",
        "            refresh_time = cache.refresh(model, epoch, args.batch_size, args.num_workers)['refresh_time_s']")
    assert training == (reference / 'new_experiments/component_ablation/training.py').read_text()
    baseline = resolve('T13_soft_online_adv2_warm20_interval10_dynamic_tau')
    metadata = {'experiment', 'title', 'gpu', 'change_summary', 'hypothesis'}
    names = ['T15_soft_online_dynamic_warm25', 'T16_soft_online_dynamic_ema']
    for name, parameter, value, gpu in [(names[0], 'online_warmup_epochs', 25, 2),
                                       (names[1], 'online_feature_model', 'ema', 3)]:
        config = resolve(name)
        assert config == read_json(suite / 'configs' / f'{name}.json')
        assert {key for key in config if config[key] != baseline[key]} - metadata == {parameter}
        assert config[parameter] == value and config['gpu'] == gpu
    from new_experiments.component_ablation.latent_domain import refresh_due
    schedules = {}
    for name in names:
        config = resolve(name)
        schedules[name] = [e for e in range(100) if refresh_due(e, config['online_warmup_epochs'], 10, 0)]
        assert schedules[name] == list(range(config['online_warmup_epochs'], 100, 10))
    from new_experiments.component_ablation.evaluation import verify_standard_confidence
    verify_standard_confidence()

    wrapper = checks / 'ema_after_training.py'
    wrapper.write_text('''import json
from pathlib import Path
import sys
import torch

snapshot = Path(__file__).resolve().parents[1] / 'source_snapshot'
sys.path.insert(0, str(snapshot))
from new_experiments.component_ablation.bootstrap import setup
setup(snapshot)
from new_experiments.component_ablation import training
from new_experiments.component_ablation.latent_domain import DomainTargetCache

original = DomainTargetCache.refresh
def inspect_refresh(cache, model, completed_epochs, batch_size, workers):
    assert completed_epochs == 1
    folder = cache.folder.parent
    state = torch.load(folder / 'training_state.pt', map_location='cpu')
    assert state['global_step'] == 2 and state['ema_updates'] == 2
    actual = model.state_dict()
    assert set(actual) == set(state['ema'])
    assert all(torch.equal(value.detach().cpu(), state['ema'][key]) for key, value in actual.items())
    differences = sum(not torch.equal(value, state['model'][key]) for key, value in state['ema'].items()
                      if value.is_floating_point())
    assert differences > 0
    assert all(not parameter.requires_grad for parameter in model.parameters())
    (folder / 'ema_feature_source_check.json').write_text(json.dumps(dict(
        completed_epochs=completed_epochs, supplied_model_matches_saved_ema=True,
        matched_tensors=len(actual), floating_tensors_different_from_student=differences,
        global_step=state['global_step'], ema_updates=state['ema_updates'])) + '\\n')
    return original(cache, model, completed_epochs, batch_size, workers)
DomainTargetCache.refresh = inspect_refresh
# Verification only: exercise the feature switch after an optimizer/EMA update.
training.refresh_due = lambda completed, warmup, interval, last: completed == 1
training.main()
''')
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='3', CUDA_DEVICE_ORDER='PCI_BUS_ID',
        OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MPLBACKEND='Agg',
        CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONDONTWRITEBYTECODE='1')
    output = checks / 'ema_training'
    command = [sys.executable, '-u', str(wrapper), '--experiment', names[1], '--results_path', str(output),
        '--epochs', '100', '--seed', '11', '--batch_size', '12', '--num_workers', '8',
        '--smoke_steps', '2', '--smoke_epochs', '2']
    with (checks / 'ema_training.log').open('xb') as log:
        subprocess.run(command, cwd=snapshot, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
    folder = output / names[1]
    witness = read_json(folder / 'ema_feature_source_check.json')
    assert witness['supplied_model_matches_saved_ema']
    state = torch.load(folder / 'training_state.pt', map_location='cpu')
    assert state['config']['online_feature_model'] == 'ema' and state['config']['online_student'] == 'detection_ema_student'
    assert state['epoch'] == 2 and state['global_step'] == 4 and state['ema_updates'] == 4
    soft = state['latent_domain']['soft'].copy()
    assert state['latent_domain']['last_refresh_epoch'] == 1
    with np.load(folder / 'domain_cache/epoch_001.npz', allow_pickle=False) as archive:
        assert archive['soft'].shape == (12742, 2) and np.array_equal(archive['soft'], soft)
        margin = np.abs(archive['distances'][:, 0] - archive['distances'][:, 1])
        assert float(archive['temperature']) == .5 * np.median(margin)
    del state
    command[command.index('--smoke_epochs') + 1] = '3'
    with (checks / 'ema_training_resume.log').open('xb') as log:
        subprocess.run([*command, '--resume'], cwd=snapshot, env=environment,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    state = torch.load(folder / 'training_state.pt', map_location='cpu')
    assert state['epoch'] == 3 and state['global_step'] == 6 and state['ema_updates'] == 6
    assert np.array_equal(state['latent_domain']['soft'], soft)
    atomic_json(suite / 'verification.json', dict(passed=True,
        scope='feature_source_switch_after_training_full_source_refresh_and_checkpoint_resume',
        unchanged_python_sources=unchanged, trainer_changes_only_feature_source_selection_and_metadata=True,
        feature_source_default_preserves_student=True, actual_model_matches_saved_ema=witness,
        reused_existing_ema=True, full_source_gpu_smoke_refresh=True, source_images=12742,
        gpu_smoke_device=3, smoke_training_epochs=3, smoke_optimizer_steps=6,
        ema_updates_restored_on_resume=True, targets_kept_on_resume=True,
        refresh_epochs_after_completed_training=schedules, standard_decoder_unchanged=True))
    print('ONLINE_FEATURE_VERIFICATION_PASSED', flush=True)
