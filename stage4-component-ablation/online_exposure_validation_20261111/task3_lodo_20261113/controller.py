"""Execute the six preregistered LODO jobs with source-only checkpoint locking."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from common import ROOT, PYTHON, read, write, csv_rows, csv_write, jsonl
from runtime import run_gpu, notify

COUNTRIES = ['India', 'Japan', 'United_States']
METHODS = read(ROOT/'locked_plan.json')['methods']


def same(a, b):
    import torch
    if torch.is_tensor(a):
        return torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def check_pair(fold):
    marker = ROOT/'checks'/fold/'pair_verified.json'
    if marker.exists():
        assert read(marker)['passed']
        return
    gpu = None
    for method in ['Fixed', 'Online']:
        out = ROOT/'checks'/fold/method
        command = [PYTHON, str(ROOT/'train_fold.py'), '--fold', fold, '--experiment', METHODS[method],
                   '--results_path', str(out), '--smoke_steps', '3', '--smoke_epochs', '2', '--num_workers', '0']
        gpu = run_gpu(f'check_{fold}_{method}', command, preferred_gpu=gpu)
    import torch
    left = torch.load(ROOT/'checks'/fold/'Fixed'/METHODS['Fixed']/'training_state.pt', map_location='cpu')
    right = torch.load(ROOT/'checks'/fold/'Online'/METHODS['Online']/'training_state.pt', map_location='cpu')
    keys = ['model', 'ema', 'ema_updates', 'optimizer', 'discriminators', 'critic_optimizers',
            'torch_rng', 'cuda_rng', 'numpy_rng', 'python_rng', 'loader_generator_rng', 'global_step']
    assert all(same(left[k], right[k]) for k in keys), fold
    write(marker, dict(passed=True, same_physical_gpu=gpu, compared_fields=keys, source_only=True))


def check_refresh():
    marker = ROOT/'checks/refresh_verified.json'
    if marker.exists():
        assert read(marker)['passed']
        return
    out = ROOT/'checks/refresh'
    run = out/METHODS['Online']
    if not (run/'completion.json').exists():
        run_gpu('check_refresh', [PYTHON, str(ROOT/'train_fold.py'), '--fold', 'India',
                '--experiment', METHODS['Online'], '--results_path', str(out), '--smoke_steps', '1',
                '--smoke_epochs', '2', '--num_workers', '0', '--smoke_refresh'])
    metrics = jsonl(run/'domain_cache/refresh_metrics.jsonl')
    artifacts = read(ROOT/'folds/India/artifacts_complete.json')
    assert len(metrics) == 1 and metrics[0]['completed_epochs'] == 0
    assert metrics[0]['next_training_epoch'] == 1
    assert metrics[0]['source_images'] == artifacts['train_images']
    cache = np.load(run/'domain_cache/epoch_000.npz')
    assert cache['temperature'] == artifacts['initial_temperature']
    write(marker, dict(passed=True, full_fold_refresh=True, fixed_temperature=True,
                       heldout_excluded=True, smoke_refresh_completed_epoch=0, first_training_epoch=1))


def select(fold, method):
    folder = ROOT/'folds'/fold/'runs'
    run = folder/METHODS[method]
    online = folder/METHODS['Online']
    events = [e for e in jsonl(online/'effective_refresh_events.jsonl') if e['center_refitted']]
    if len(events) < 3:
        return None
    start = int(events[2]['first_training_epoch'])+9
    metrics = csv_rows(run/'metrics/metrics_epoch.csv')
    trace = jsonl(run/'checkpoint_exposure.jsonl')
    assert len(metrics) == len(trace) == 100
    assert all((run/'epochs'/f'epoch_{e:03d}.pt').exists() for e in range(1, 101))
    result = []
    for protocol, first in [('A', 1), ('B', start), ('epoch100', 100)]:
        if first > 100:
            continue
        row = min((m for m in metrics if int(m['epoch']) >= first), key=lambda m: float(m['val_loss']))
        epoch = int(row['epoch'])
        detail = trace[epoch-1]
        if method == 'Online' and protocol == 'B':
            assert detail['mature_eligible'] and detail['mature_start'] == start
        result.append(dict(fold=fold, method=method, protocol=protocol, start_epoch=first,
            selected_epoch=epoch, source_val_loss=float(row['val_loss']),
            checkpoint=str(run/'epochs'/f'epoch_{epoch:03d}.pt'),
            center_refits_exposed=detail['center_refits_exposed'], target_updates_exposed=detail['target_updates_exposed'],
            time_matched_fixed=method == 'Fixed' and protocol == 'B', heldout_AP_used=False))
    csv_write(run/'checkpoint_selection.csv', result)
    write(run/'selection_locked.json', dict(source_only=True, rows=result, complete_epoch_states=100))
    return result


def finish(fold, method):
    run = ROOT/'folds'/fold/'runs'/METHODS[method]
    if (run/'evaluation_complete.json').exists():
        return True
    selections = select(fold, method)
    if selections is None:
        return False
    for epoch in sorted({r['selected_epoch'] for r in selections}):
        out = run/f'evaluation_epoch_{epoch:03d}'
        if not (out/'completion.json').exists():
            run_gpu(f'evaluate_{fold}_{method}_{epoch:03d}', [PYTHON, str(ROOT/'evaluate_fold.py'),
                '--checkpoint', str(run/'epochs'/f'epoch_{epoch:03d}.pt'), '--output', str(out),
                '--label', f'LODO_{fold}_{method}'])
        assert read(out/'completion.json')['images'] == 9433
    write(run/'evaluation_complete.json', dict(complete=True, epochs=sorted({r['selected_epoch'] for r in selections}),
          images_per_checkpoint=9433, complete_epoch_states=100))
    write(run/'job_status.json', dict(phase='complete', complete=True))
    notify(f'{fold}_{method}_complete', f'LODO {fold}/{method}完成100轮及源锁定A/B/100标准评估。先核验本折状态和选权，不据留出国或四未见AP改其他已锁定任务。')
    return True


def one(fold, method):
    run = ROOT/'folds'/fold/'runs'/METHODS[method]
    if (run/'evaluation_complete.json').exists():
        return
    def monitor(process):
        while process.poll() is None:
            if (run/'epoch050_saved.json').exists():
                notify(f'{fold}_{method}_epoch050', f'LODO {fold}/{method}达到50轮。使用本目录audit_milestone.py --fold {fold} --method {method}核验完整状态、内部源loss、实际暴露及留出排除；保持100轮原训练。')
                return
            time.sleep(60)
    if not (run/'completion.json').exists():
        command = [PYTHON, str(ROOT/'train_fold.py'), '--fold', fold, '--experiment', METHODS[method],
                   '--results_path', str(run.parent)]
        if (run/'training_state.pt').exists():
            command += ['--resume']
        write(run/'job_status.json', dict(phase='training', complete=False))
        run_gpu(f'train_{fold}_{method}', command, monitor=monitor)
    write(run/'job_status.json', dict(phase='trained_source_selection', complete=False))
    finish(fold, method)


def main():
    write(ROOT/'controller.json', dict(pid=os.getpid(), started=datetime.now().isoformat()))
    try:
        assert read(ROOT/'fold_preparation_complete.json')['complete']
        write(ROOT/'status.json', dict(phase='source_only_preflight', complete=False))
        with ThreadPoolExecutor(max_workers=4) as pool:
            fs = [pool.submit(check_pair, c) for c in COUNTRIES]+[pool.submit(check_refresh)]
            for f in as_completed(fs):
                f.result()
        write(ROOT/'preflight_complete.json', dict(passed=True, folds=COUNTRIES, full_refresh=True))
        write(ROOT/'status.json', dict(phase='six_locked_training_jobs', complete=False))
        write(ROOT.parent/'status.json', dict(phase='task3_lodo_active', complete=False,
              task2_complete=True, task3_directory=str(ROOT), task3_controller_pid=os.getpid()))
        failures = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            fs = {pool.submit(one, c, m): (c, m) for c in COUNTRIES for m in ['Fixed', 'Online']}
            for f in as_completed(fs):
                try:
                    f.result()
                except Exception as error:
                    c, m = fs[f]
                    write(ROOT/'folds'/c/'runs'/METHODS[m]/'job_status.json', dict(phase='failed', complete=False, error=str(error)))
                    notify(f'failure_{c}_{m}_{os.getpid()}', f'LODO {c}/{m}接续中断：{error}。仅修复该组，保留其他活跃任务和已完成产物。')
                    failures.append((c, m))
        if failures:
            raise RuntimeError(f'Unresolved LODO jobs: {failures}')
        with ThreadPoolExecutor(max_workers=4) as pool:
            fs = [pool.submit(finish, c, m) for c in COUNTRIES for m in ['Fixed', 'Online']]
            assert all(f.result() for f in fs)
        stats_python = ROOT.parents[2]/'stage0-latent_domain_analysis/.venv/bin/python'
        subprocess.run([str(stats_python), str(ROOT/'semantic_audit.py')], cwd=ROOT, check=True)
        subprocess.run([PYTHON, str(ROOT/'summarize.py')], cwd=ROOT, check=True)
        write(ROOT/'status.json', dict(phase='task3_complete_decision_required', complete=True))
        notify('task3_complete', '三折×Fixed/Online六组完成。先读leave_one_source_domain_out.md及paired_fold_deltas.csv，以预登记主协议A的三个留出国趋势决定是否配对多seed；不按原四未见AP改参数或选择B。')
    except Exception as error:
        write(ROOT/'status.json', dict(phase='pipeline_failed', complete=False, error=str(error)))
        notify(f'pipeline_failure_{os.getpid()}', f'LODO接续中断：{error}。保留有效产物，仅修复实际缺失步骤，不重启仍活跃的训练。')
        raise


if __name__ == '__main__':
    main()
