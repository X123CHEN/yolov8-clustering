"""Run the next experiment after the assigned GPU's previous evaluation."""
import fcntl
import os
from pathlib import Path
import sys
import time

suite = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(suite / 'source_snapshot'))
from new_experiments.component_ablation.workflow import atomic_json, read_csv, read_json, stamp, summarize

name = sys.argv[1]
previous = suite.parent / 'round01_100ep_seed11_20261024'
predecessor = {'T05_hard_fixed_adv2': 'T03_hard_online_interval10',
               'T06_soft_fixed_adv3': 'T04_soft_online_dynamic_tau'}[name]
config = read_json(suite / 'configs' / f'{name}.json')
assert read_json(suite / 'verification.json')['passed']

def update(phase):
    with (suite / 'report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read_json(suite / 'status.json')
        state['jobs'][name].update(phase=phase, gate_pid=os.getpid(), updated_at=stamp(),
                                   predecessor_suite=str(previous), predecessor=predecessor)
        state['complete'] = all(j['phase'] in ('complete', 'not_run_goal_reached') for j in state['jobs'].values())
        atomic_json(suite / 'status.json', state)
        summarize(suite)

update('waiting_for_predecessor')
print(stamp(), name, 'WAITING_FOR', predecessor, flush=True)
while True:
    phase = read_json(previous / 'status.json')['jobs'][predecessor]['phase']
    if phase == 'failed':
        raise RuntimeError(f'Previous experiment failed: {predecessor}')
    if phase == 'complete':
        break
    time.sleep(300)

if name == 'T06_soft_fixed_adv3' and any(
        row['phase'] == 'complete' and row['all7_voc_map50'] and float(row['all7_voc_map50']) >= .41
        for row in read_csv(previous / 'comparison.csv')):
    update('not_run_goal_reached')
    print(stamp(), name, 'NOT_RUN_GOAL_REACHED_IN_ROUND01', flush=True)
else:
    print(stamp(), name, 'STARTING_QUEUE', flush=True)
    script = suite / 'launch_logs' / f"queue_gpu{config['gpu']}.sh"
    os.execvp('bash', ['bash', str(script)])
