"""CPU audit of one fold's immutable 50th or 100th complete state."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import numpy as np
import torch
from common import ROOT, read, write, csv_rows, jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', required=True)
    parser.add_argument('--method', required=True, choices=['Fixed', 'Online'])
    parser.add_argument('--epoch', type=int, choices=[50, 100], default=50)
    args = parser.parse_args()
    name = read(ROOT/'locked_plan.json')['methods'][args.method]
    run = ROOT/'folds'/args.fold/'runs'/name
    n = args.epoch
    files = [run/'epochs'/f'epoch_{e:03d}.pt' for e in range(1, n+1)]
    assert all(p.stat().st_size > 150*1024**2 for p in files)
    assert len({p.stat().st_ino for p in files}) == n
    metrics = csv_rows(run/'metrics/metrics_epoch.csv')[:n]
    trace = jsonl(run/'checkpoint_exposure.jsonl')[:n]
    assert len(metrics) == len(trace) == n and all(r['complete_epoch'] for r in trace)
    state = torch.load(files[-1], map_location='cpu')
    assert state['epoch'] == n
    assert state['global_step'] == state['ema_updates'] == sum(int(m['steps']) for m in metrics)
    assert state['exposure_record'] == {k: trace[-1][k] for k in state['exposure_record']}
    assert state['source_validation_loss'] == float(metrics[-1]['val_loss'])
    required = {'optimizer', 'discriminators', 'critic_optimizers', 'loader_generator_rng',
                'torch_rng', 'cuda_rng', 'numpy_rng', 'python_rng', 'fixed_scaler'}
    assert required <= state.keys()
    artifacts = read(ROOT/'folds'/args.fold/'artifacts_complete.json')
    assert artifacts['heldout'] == args.fold and artifacts['fitted_on_training_only']
    assert state['config']['unique_train_images'] == artifacts['train_images']
    assert state['config']['validation_images'] == artifacts['validation_images']
    initial = np.load(run/'domain_cache/epoch_000.npz')
    current = np.load(run/'domain_cache'/f"epoch_{trace[-1]['center_version']:03d}.npz")
    assert current['temperature'] == initial['temperature']
    events = [e for e in jsonl(run/'effective_refresh_events.jsonl') if e['first_training_epoch'] <= n]
    if args.method == 'Online':
        assert len(events) == trace[-1]['center_refits_exposed']
    else:
        assert not events and trace[-1]['center_refits_exposed'] == 0
    best = min(metrics, key=lambda m: float(m['val_loss']))
    result = dict(passed=True, fold=args.fold, method=args.method, completed_epochs_audited=n,
                  full_epoch_states=n, global_steps=state['global_step'], exposure=trace[-1],
                  source_loss=float(metrics[-1]['val_loss']), prefix_best_epoch=int(best['epoch']),
                  prefix_best_loss=float(best['val_loss']), heldout_excluded=True, new_GPU_jobs=0)
    write(run/f'epoch{n:03d}_audit.json', result)
    print(result)


if __name__ == '__main__':
    main()
