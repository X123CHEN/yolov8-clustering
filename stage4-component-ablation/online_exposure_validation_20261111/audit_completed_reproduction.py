"""Audit completed source-locked selections and retain their evaluation summary."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import statistics
from pathlib import Path
import torch
from common import ROOT, read, write, csv_rows, csv_write, jsonl


def audit(tag):
    item = read(ROOT/'experiment_manifest.json')[tag]
    folder = ROOT/'reproductions'/tag
    run = folder/item['name']
    metrics = csv_rows(run/'metrics/metrics_epoch.csv')
    trace = jsonl(run/'checkpoint_exposure.jsonl')
    selections = csv_rows(folder/'checkpoint_selection.csv')
    assert len(metrics) == len(trace) == 100
    assert [int(r['epoch']) for r in metrics] == list(range(1, 101))
    assert all(r['complete_epoch'] and r['FAB_initial_group_preserved'] for r in trace)
    assert read(run/'completion.json')['epochs_completed'] == 100
    assert read(folder/'evaluation_complete.json')['complete']
    stats = [(run/'epochs'/f'epoch_{e:03d}.pt').stat() for e in range(1, 101)]
    assert all(s.st_size > 150*1024**2 for s in stats)
    assert len({s.st_ino for s in stats}) == 100
    if not item['online']:
        assert all(r['center_refits_exposed'] == r['target_updates_exposed'] == 0 for r in trace)
    required = {'model', 'ema', 'optimizer', 'discriminators', 'critic_optimizers',
                'torch_rng', 'cuda_rng', 'numpy_rng', 'python_rng', 'loader_generator_rng',
                'scheduler', 'exposure_record', 'source_validation_loss', 'fixed_scaler'}
    results, domains = [], []
    source = {'India', 'Japan', 'United_States'}
    for row in selections:
        epoch, start = int(row['selected_epoch']), int(row['start_epoch'])
        best = min((m for m in metrics if int(m['epoch']) >= start), key=lambda m: float(m['val_loss']))
        assert int(best['epoch']) == epoch
        assert float(best['val_loss']) == float(row['source_val_loss'])
        assert row['new_test_metrics_used_for_selection'] == 'False'
        state = torch.load(row['checkpoint'], map_location='cpu')
        assert required <= state.keys() and state['epoch'] == epoch
        assert state['source_validation_loss'] == float(row['source_val_loss'])
        assert state['exposure_record'] == {k: trace[epoch-1][k] for k in state['exposure_record']}
        assert state['global_step'] == state['ema_updates'] == sum(t['optimizer_steps'] for t in trace[:epoch])
        del state
        evaluation = folder/f'evaluation_epoch_{epoch:03d}'
        reused = (evaluation/'reused_evaluation.json').exists()
        if reused:
            ref = read(evaluation/'reused_evaluation.json')
            assert ref['EMA_tensor_values_and_dtypes_identical'] and ref['protocol_and_test_lists_match']
            evaluation = Path(ref['evaluation'])
        done, config = read(evaluation/'completion.json'), read(evaluation/'evaluation_config.json')
        data = csv_rows(evaluation/'summary.csv')
        assert done['domains_completed'] == 7 and done['images'] == 9433 and not done['smoke_test']
        assert len(data) == 7 and sum(int(d['images']) for d in data) == 9433
        assert not config['tta'] and config['input_shape'] == [640, 640]
        assert config['strict_load'] and config['confidence_mode'] == 'max_class_sigmoid'
        result = dict(row, selected_epoch=epoch, source_val_loss=float(row['source_val_loss']),
                      evaluation=str(evaluation), reused_identical_ema=reused)
        all_domains = {d['domain'] for d in data}
        for name, names in [('all7', all_domains), ('source3', source), ('unseen4', all_domains-source)]:
            result[name] = statistics.mean(float(d['voc_map50']) for d in data if d['domain'] in names)
        results.append(result)
        domains.extend(dict(protocol=row['protocol'], **d) for d in data)
    report = dict(passed=True, experiment=tag, complete_epoch_states=100, distinct_epoch_inodes=100,
                  state_GiB=sum(s.st_size for s in stats)/1024**3, selection_source_only=True,
                  results=results, queue_changed=False, new_GPU_jobs_by_audit=0)
    write(folder/'completion_audit.json', report)
    csv_write(folder/'completion_comparison.csv', results)
    csv_write(folder/'completion_per_domain.csv', domains)
    lines = [f'# {tag}完整暴露复现结果', '',
             '100轮seed11训练完成，100份独立完整训练状态保留。所选状态的训练字段、源loss、优化步数和暴露记录核验通过。每个权重均按标准单视图七域9433张评估，指标为各域VOC AP50宏平均。', '',
             '|协议|选权轮|源验证loss|有效中心更新次数|七域/%|源三域/%|未见四域/%|',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in results:
        lines.append(f"|{r['protocol']}|{r['selected_epoch']}|{r['source_val_loss']:.9f}|{r['center_refits_exposed']}|{100*r['all7']:.6f}|{100*r['source3']:.6f}|{100*r['unseen4']:.6f}|")
    lines += ['', 'A为1—100轮最低源验证检测loss。B在预先确定的合格窗口内选最低源loss，选权不使用测试指标。']
    if not item['online']:
        lines += ['', '本组为Fixed，不存在Online中心更新或目标刷新；B采用匹配Online的后期时间窗口。']
    a = results[0]
    for b in results[1:-1]:
        lines += ['', f"{b['protocol']}相对A：七域{100*(b['all7']-a['all7']):+.6f}个百分点，源三域{100*(b['source3']-a['source3']):+.6f}个百分点，未见四域{100*(b['unseen4']-a['unseen4']):+.6f}个百分点。"]
    lines += ['', '逐张量相同EMA及相同协议的历史预测已记录来源后复用。锁定队列继续，当前结果不改变实验名单；Online增益须做相同时间窗口配对比较。']
    (folder/'completion_audit.md').write_text('\n'.join(lines)+'\n')
    index = read(ROOT/'milestone_audits.json')
    index[f'{tag}_completion'] = dict(passed=True, complete_epoch_states=100, selection_source_only=True,
                                    queue_changed=False, report=str(folder/'completion_audit.md'))
    write(ROOT/'milestone_audits.json', index)
    event_file = ROOT/'milestone_events.jsonl'
    if not any(e.get('event') == 'completion_audit_complete' and e.get('experiment') == tag for e in jsonl(event_file)):
        import json
        with event_file.open('a') as out:
            out.write(json.dumps(dict(event='completion_audit_complete', experiment=tag, passed=True,
                                      training_unchanged=True, new_GPU_jobs=0,
                                      report=str(folder/'completion_audit.md')), ensure_ascii=False)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', required=True)
    audit(parser.parse_args().tag)
