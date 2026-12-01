"""Verify one completed LODO job's source selections and locked evaluations."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
from pathlib import Path
import statistics
import torch
from common import ROOT, read, write, csv_rows, csv_write, jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', required=True)
    parser.add_argument('--method', required=True, choices=['Fixed', 'Online'])
    args = parser.parse_args()
    plan = read(ROOT/'locked_plan.json')
    folder = ROOT/'folds'/args.fold
    run = folder/'runs'/plan['methods'][args.method]
    complete = read(run/'evaluation_complete.json')
    assert complete['complete'] and complete['complete_epoch_states'] == 100
    assert read(run/'epoch100_audit.json')['passed']
    metrics, trace = csv_rows(run/'metrics/metrics_epoch.csv'), jsonl(run/'checkpoint_exposure.jsonl')
    assert len(metrics) == len(trace) == 100
    labels = csv_rows(folder/'project/stage0-latent_domain_analysis/results/final_cluster_labels.csv')
    paths = read(run/'domain_cache/image_index.json')
    countries = set(plan['folds'])-{args.fold}
    assert {r['country'] for r in labels} == countries
    assert set(paths) == {r['image_path'] for r in labels}
    config = read(run/'run_config.json')
    validation = [line.split()[0] for line in Path(config['val_txt']).read_text().splitlines() if line.strip()]
    assert not set(paths) & set(validation)
    assert all(f'/{args.fold}/' not in p for p in paths+validation)
    events = [e for e in jsonl(folder/'runs'/plan['methods']['Online']/'effective_refresh_events.jsonl') if e['center_refitted']]
    start = events[2]['first_training_epoch']+9
    results = []
    for row in csv_rows(run/'checkpoint_selection.csv'):
        epoch, first = int(row['selected_epoch']), int(row['start_epoch'])
        assert row['heldout_AP_used'] == 'False'
        assert first == {'A': 1, 'B': start, 'epoch100': 100}[row['protocol']]
        best = min((m for m in metrics if int(m['epoch']) >= first), key=lambda m: float(m['val_loss']))
        assert int(best['epoch']) == epoch and float(best['val_loss']) == float(row['source_val_loss'])
        if epoch != 100:
            state = torch.load(row['checkpoint'], map_location='cpu')
            assert state['epoch'] == epoch and state['source_validation_loss'] == float(row['source_val_loss'])
            assert state['exposure_record'] == {k: trace[epoch-1][k] for k in state['exposure_record']}
            assert state['global_step'] == state['ema_updates'] == sum(t['optimizer_steps'] for t in trace[:epoch])
            assert {'model', 'ema', 'optimizer', 'critic_optimizers', 'discriminators', 'loader_generator_rng',
                    'torch_rng', 'cuda_rng', 'numpy_rng', 'python_rng', 'fixed_scaler'} <= state.keys()
            del state
        evaluation = run/f'evaluation_epoch_{epoch:03d}'
        done, protocol = read(evaluation/'completion.json'), read(evaluation/'evaluation_config.json')
        data = csv_rows(evaluation/'summary.csv')
        assert done['domains_completed'] == 7 and done['images'] == 9433 and not done['smoke_test']
        assert len(data) == 7 and sum(int(r['images']) for r in data) == 9433
        assert not protocol['tta'] and protocol['strict_load'] and protocol['input_shape'] == [640, 640]
        assert protocol['confidence_mode'] == 'max_class_sigmoid'
        assert Path(protocol['weights']) == run/f'evaluation_epoch_{epoch:03d}_ema.pth'
        result = dict(row, selected_epoch=epoch, source_val_loss=float(row['source_val_loss']),
            heldout_AP50=float(next(r['voc_map50'] for r in data if r['domain'] == args.fold)),
            training_country_mean=statistics.mean(float(r['voc_map50']) for r in data if r['domain'] in countries),
            all7=statistics.mean(float(r['voc_map50']) for r in data))
        results.append(result)
    report = dict(passed=True, fold=args.fold, method=args.method, complete_epoch_states=100,
                  heldout_excluded=True, selection_source_only=True, primary_protocol='A', results=results,
                  actual_mature_start=start, queue_changed=False, new_GPU_jobs=0)
    write(run/'completion_audit.json', report)
    csv_write(run/'completion_comparison.csv', results)
    lines = [f'# 留出{args.fold} / {args.method}完整结果核验', '',
             '100轮seed11完成，逐轮100份完整训练状态保留；末轮与所选状态、内部源loss选权和七域单视图9433张评估核验通过。留出国不参与训练、聚类拟合、内部验证或选权。', '',
             '|协议|选权轮|源loss|已生效中心更新次数|留出国AP50/%|两个训练国平均AP50/%|七域AP50/%|',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in results:
        lines.append(f"|{r['protocol']}|{r['selected_epoch']}|{r['source_val_loss']:.9f}|{r['center_refits_exposed']}|{100*r['heldout_AP50']:.6f}|{100*r['training_country_mean']:.6f}|{100*r['all7']:.6f}|")
    lines += ['', '主协议保持A，B及100轮为预登记诊断；不会据本折留出AP或原四未见AP改选协议、窗口、参数或其他锁定任务。完整配对与跨Fold结论待锁定队列完成后汇总。']
    (run/'completion_audit.md').write_text('\n'.join(lines)+'\n')
    p = ROOT/'milestone_audits.json'
    index = read(p) if p.exists() else {}
    index[f'{args.fold}_{args.method}_completion'] = dict(passed=True, report=str(run/'completion_audit.md'),
        complete_epoch_states=100, heldout_excluded=True, selection_source_only=True, queue_changed=False)
    write(p, index)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
