"""Evaluate the completed fourth-batch checkpoints with the frozen protocol."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

suite = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(suite.parents[2]))
from new_experiments.component_ablation.workflow import (
    PROTOCOL_KEYS, atomic_json, read_csv, read_json, stamp)
from new_experiments.component_ablation.tuning import report

name, gpu = sys.argv[1:]
folder = suite / name
worker_lock = (folder / 'worker.lock').open('a')
fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def update(phase, **extra):
    with (suite / 'report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read_json(suite / 'status.json')
        state['jobs'][name].update(phase=phase, worker_pid=os.getpid(),
            updated_at=stamp(), testing_policy='authorized_deferred_test', **extra)
        state['complete'] = all(j['phase'] == 'complete' for j in state['jobs'].values())
        if state['complete']:
            state['completion_scope'] = 'training_and_evaluation'
        atomic_json(suite / 'status.json', state)
        report(suite)


try:
    config = read_json(suite / 'configs' / f'{name}.json')
    done = read_json(folder / 'completion.json')
    if (done.get('epochs_completed') != 100 or done.get('smoke_test')
            or len(read_csv(folder / 'metrics/metrics_epoch.csv')) != 100):
        raise RuntimeError('The 100-epoch training must be complete before testing')
    command = [sys.executable, '-u', '-m', 'new_experiments.component_ablation.evaluate',
        '--weights', str(folder / 'best_epoch_weights.pth'),
        '--output', str(folder / 'testing'), '--experiment', name,
        '--seed', str(config['seed'])]
    environment = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=gpu,
        OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
        MPLBACKEND='Agg', CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONDONTWRITEBYTECODE='1')
    started = time.monotonic()
    with (folder / 'testing.log').open('xb', buffering=0) as log:
        log.write((repr(command) + '\n').encode())
        process = subprocess.Popen(command, cwd=suite / 'source_snapshot', env=environment,
            stdout=log, stderr=subprocess.STDOUT)
        update('testing', child_pid=process.pid, testing_started_at=stamp(),
            testing_gpu=int(gpu), automatic_testing_disabled=False,
            selected_epoch=read_json(folder / 'best_checkpoint.json')['epoch'])
        code = process.wait()
    timing = read_json(folder / 'timing.json')
    timing['testing_s'] = time.monotonic() - started
    atomic_json(folder / 'timing.json', timing)
    if code:
        raise subprocess.CalledProcessError(code, command)
    actual = read_json(folder / 'testing/evaluation_config.json')
    historical = read_json(suite / 'run_manifest.json')['historical_evaluation']
    if any(actual[key] != historical[key] for key in PROTOCOL_KEYS):
        raise RuntimeError('Evaluation protocol differs from the standard protocol')
    done = read_json(folder / 'testing/completion.json')
    if done.get('images') != 9433 or done.get('domains_completed') != 7 or done.get('smoke_test'):
        raise RuntimeError('Seven-domain evaluation is incomplete')
    update('complete', testing_completed_at=stamp())
    print(stamp(), name, 'SEVEN_DOMAIN_TEST_COMPLETE', flush=True)
except BaseException as error:
    update('failed', error=repr(error))
    raise
