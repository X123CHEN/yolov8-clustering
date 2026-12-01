"""Finish the active training jobs without launching seven-domain evaluation."""
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import time

suite = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(suite.parents[2]))
from new_experiments.component_ablation.workflow import atomic_json, read_json, stamp
from new_experiments.component_ablation.tuning import report

control = read_json(suite / 'runtime_control.json')
control['supervisor_pid'] = os.getpid()
atomic_json(suite / 'runtime_control.json', control)
pending = set(control['jobs'])


def running(pid):
    path = Path(f'/proc/{pid}/stat')
    try:
        return path.read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


while pending:
    with (suite / 'report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read_json(suite / 'status.json')
        for name in list(pending):
            item, folder = control['jobs'][name], suite / name
            with (folder / 'metrics/metrics_epoch.csv').open() as stream:
                epochs = len(list(csv.DictReader(stream)))
            best = read_json(folder / 'best_checkpoint.json')
            job = state['jobs'][name]
            job.update(epochs_completed=epochs, selected_epoch=best.get('epoch'),
                       updated_at=stamp(), testing_policy='skipped_by_user')
            if running(item['training_pid']):
                continue
            done = read_json(folder / 'completion.json')
            if done.get('epochs_completed') == 100 and not done.get('smoke_test') and epochs == 100:
                job.update(phase='trained_no_test', training_completed_at=stamp())
                timing = read_json(folder / 'timing.json')
                if 'training_s' not in timing and item['training_started_at_unix'] is not None:
                    timing['training_s'] = (folder / 'completion.json').stat().st_mtime - item['training_started_at_unix']
                    timing['training_timing_source'] = 'completion_file_mtime_minus_process_start'
                timing['testing_s'] = None
                atomic_json(folder / 'timing.json', timing)
            else:
                job.update(phase='failed', error='Training exited before its 100-epoch completion record')
            if Path(f"/proc/{item['worker_pid']}").exists():
                os.kill(item['worker_pid'], signal.SIGKILL)
            pending.remove(name)
            print(stamp(), name, job['phase'], 'SEVEN_DOMAIN_TEST_NOT_STARTED', flush=True)
        state['complete'] = all(j['phase'] in ('trained_no_test', 'complete') for j in state['jobs'].values())
        state['completion_scope'] = 'training_only'
        atomic_json(suite / 'status.json', state)
        report(suite)
    if pending:
        time.sleep(30)

control['closed_at'] = stamp()
atomic_json(suite / 'runtime_control.json', control)
