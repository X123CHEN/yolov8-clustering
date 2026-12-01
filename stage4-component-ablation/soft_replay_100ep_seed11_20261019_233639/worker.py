"""Replay the archived S4 Soft run, evaluate it, and compare saved artifacts."""
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SUITE = Path(__file__).resolve().parent
MANIFEST = json.loads((SUITE / 'replay_manifest.json').read_text())
NAME = MANIFEST['experiment']
RUN = SUITE / NAME
REFERENCE = Path(MANIFEST['reference_run'])
PROJECT = SUITE.parent.parent
ENTRY = SUITE / 'source_snapshot/run_components.py'
METRICS = ('train_loss', 'val_loss', 'map_50', 'steps', 'images_per_step',
           'loss_yolo', 'loss_triplet', 'loss_critic', 'loss_generator')


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    if not path.exists():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def progress():
    rows = [r for r in read_csv(RUN / 'metrics/metrics_epoch.csv')
            if all(r.get(k) not in (None, '') for k in METRICS)]
    reference = read_csv(REFERENCE / 'metrics/metrics_epoch.csv')
    differences = [dict(epoch=int(row['epoch']), field=key,
                        reference=old[key], replay=row[key])
                   for row, old in zip(rows, reference) for key in METRICS
                   if float(row[key]) != float(old[key])]
    return dict(epochs_completed=len(rows), compared_epochs=min(len(rows), len(reference)),
                first_metric_difference=differences[0] if differences else None)


def status(phase, **extra):
    value = dict(phase=phase, worker_pid=os.getpid(), gpu=5,
                 updated_at=datetime.now().astimezone().isoformat(), **progress(), **extra)
    temporary = SUITE / 'status.json.tmp'
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(SUITE / 'status.json')


def run(phase, command):
    with (RUN / f'{phase}.log').open('xb', buffering=0) as log:
        log.write((repr(command) + '\n').encode())
        started = time.monotonic()
        process = subprocess.Popen(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
        while True:
            status(phase, child_pid=process.pid)
            try:
                code = process.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                pass
        if code:
            raise subprocess.CalledProcessError(code, command)
        return time.monotonic() - started


def main():
    lock = (SUITE / 'worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        prefix = [sys.executable, '-u', str(ENTRY)]
        training_s = run('training', prefix + ['new_experiments.component_ablation.training',
            '--experiment', NAME, '--results_path', str(SUITE), '--epochs', '100',
            '--seed', '11', '--batch_size', '12', '--num_workers', '8',
            '--alpha_domain', str(MANIFEST['alpha_domain'])])
        done = read_json(RUN / 'completion.json')
        if done['epochs_completed'] != 100 or done['smoke_test']:
            raise RuntimeError('Full training did not complete')
        testing_s = run('testing', prefix + ['new_experiments.kway_domain.evaluation',
            '--weights', str(RUN / 'best_epoch_weights.pth'), '--output', str(RUN / 'testing'),
            '--experiment', NAME, '--seed', '11'])
        done = read_json(RUN / 'testing/completion.json')
        if done['images'] != 9433 or done['domains_completed'] != 7 or done['smoke_test']:
            raise RuntimeError('Full evaluation did not complete')
        (RUN / 'timing.json').write_text(json.dumps(dict(training_s=training_s, testing_s=testing_s), indent=2) + '\n')
        run('comparison', [sys.executable, '-u', str(SUITE / 'compare_replay.py')])
        status('complete', comparison=str(SUITE / 'replay_comparison.json'))
    except BaseException as error:
        status('failed', error=repr(error))
        raise


if __name__ == '__main__':
    main()
