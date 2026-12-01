"""Run one historical training/evaluation pair in a persistent background job."""
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

METRICS = ('train_loss', 'val_loss', 'map_50', 'steps', 'images_per_step',
           'loss_yolo', 'loss_triplet', 'loss_critic', 'loss_generator')


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    if not path.exists():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    job = Path(sys.argv[1]).resolve()
    manifest = read_json(job / 'manifest.json')
    name = manifest['experiment']
    run_dir = job / name
    reference = Path(manifest['reference_run'])
    lock = (job / 'worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    timing = {}

    def update(phase, **extra):
        rows = [r for r in read_csv(run_dir / 'metrics/metrics_epoch.csv')
                if all(r.get(k) not in (None, '') for k in METRICS)]
        old_rows = read_csv(reference / 'metrics/metrics_epoch.csv')
        first_difference = next((dict(epoch=int(row['epoch']), field=key,
            reference=old[key], replay=row[key]) for row, old in zip(rows, old_rows)
            for key in METRICS if float(row[key]) != float(old[key])), None)
        value = dict(phase=phase, gpu=manifest['gpu'], worker_pid=os.getpid(),
            updated_at=datetime.now().astimezone().isoformat(), epochs_completed=len(rows),
            first_metric_difference=first_difference, **extra)
        temp = job / 'status.json.tmp'
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
        temp.replace(job / 'status.json')

    def run(phase, command):
        with (run_dir / f'{phase}.log').open('xb', buffering=0) as stream:
            stream.write((repr(command) + '\n').encode())
            start = time.monotonic()
            process = subprocess.Popen(command, cwd=manifest['project'], stdout=stream, stderr=subprocess.STDOUT)
            while True:
                update(phase, child_pid=process.pid)
                try:
                    code = process.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    pass
            timing[phase + '_s'] = time.monotonic() - start
            (run_dir / 'timing.json').write_text(json.dumps(timing, indent=2) + '\n')
            if code:
                raise subprocess.CalledProcessError(code, command)

    try:
        prefix = [sys.executable, '-u', str(job.parent / 'run_archived.py'), str(job)]
        arguments = ['--experiment', name, '--results_path', str(job), '--epochs', '100',
                     '--seed', '11', '--batch_size', '12', '--num_workers', '8']
        if manifest['alpha_domain'] is not None:
            arguments += ['--alpha_domain', str(manifest['alpha_domain'])]
        run('training', prefix + ['training'] + arguments)
        completed = read_json(run_dir / 'completion.json')
        if completed['epochs_completed'] != 100 or completed['smoke_test']:
            raise RuntimeError('Full training is incomplete')
        arguments = ['--weights', str(run_dir / 'best_epoch_weights.pth'),
                     '--output', str(run_dir / 'testing'), '--experiment', name]
        if manifest['job'] != 's1_latent_unique':
            arguments += ['--seed', '11']
        run('testing', prefix + ['testing'] + arguments)
        completed = read_json(run_dir / 'testing/completion.json')
        if completed['images'] != 9433 or completed['domains_completed'] != 7 or completed['smoke_test']:
            raise RuntimeError('Full evaluation is incomplete')
        actual = read_json(run_dir / 'testing/evaluation_config.json')
        historical = read_json(Path(manifest['reference_evaluation']) / 'evaluation_config.json')
        keys = ('confidence_mode', 'confidence', 'nms_iou', 'score_threshold', 'input_shape',
                'letterbox', 'tta', 'classes', 'coordinates', 'test_list_sha256', 'decoder_sha256')
        if any(actual[key] != historical[key] for key in keys):
            raise RuntimeError('Evaluation protocol differs from the historical standard evaluation')
        run('comparison', [sys.executable, '-u', str(job.parent / 'compare_job.py'), str(job)])
        update('complete', comparison=str(job / '重跑对比报告.md'))
    except BaseException as error:
        update('failed', error=repr(error))
        raise


if __name__ == '__main__':
    main()
