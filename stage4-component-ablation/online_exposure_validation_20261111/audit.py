"""Audit actual saved refresh events and their observed training exposure."""
from pathlib import Path
from common import ROOT, inventory, read, write, jsonl, csv_rows, csv_write

RETEST = ['T02','T05','T10','T19','T25','T29','M01','M02','M04','M05','M06','C01','C02','C05','C07','C08','C10']
REPRODUCE = ['T02','M04','T05','T25','T19','M01','T29','M02','M05','M06','T10','C08']


def main():
    runs = inventory()
    assert len(runs) == 54
    manifest, events, checkpoints, selections, full_rows = {}, [], [], [], []
    for tag, run in sorted(runs.items()):
        cfg = read(run/'run_config.json')
        source = run.parent/'source_snapshot'
        if tag == 'C01':
            source = run.parent/'source_snapshot'
        assert (source/'train_components.py').exists(), source
        code = (source/'new_experiments/component_ablation/training.py').read_text()
        audit = jsonl(run/'epoch_audit.jsonl')
        metrics = csv_rows(run/'metrics/metrics_epoch.csv')
        assert len(audit) == len(metrics) == 100, tag
        by_epoch = {int(r['epoch']): r for r in audit}
        online, soft = cfg['online_clustering'], cfg['soft_assignment']
        center_events = jsonl(run/'domain_cache/refresh_metrics.jsonl') if online else []
        assignments = jsonl(run/'domain_cache/assignment_updates/metrics.jsonl') if online else []
        observed = []
        for kind, original in [('center_refit', center_events), ('assignment_only', assignments)]:
            for item in original:
                completed = int(item['completed_epochs'])
                field = 'last_assignment_epoch' if tag == 'C10' else 'last_refresh_epoch'
                matches = [e for e, row in by_epoch.items() if int(row.get(field, -1)) == completed]
                first = min(matches) if matches else None
                declared = item.get('next_training_epoch')
                confirmed = first is not None and (declared is None or first == int(declared))
                cache = (run/'domain_cache'/f'epoch_{completed:03d}.npz' if kind == 'center_refit'
                         else run/'domain_cache/assignment_updates'/f'epoch_{completed:03d}.npz')
                confirmed = confirmed and cache.exists() and 'cache.batch(image_indices' in code
                if first is not None:
                    confirmed = confirmed and int(by_epoch[first]['last_refresh_epoch']) == (
                        completed if kind == 'center_refit' else int(item['center_epoch']))
                observed.append(dict(experiment=tag, kind=kind, completed_epochs=completed,
                     target_generated_after_epoch=completed, first_training_epoch=first,
                     center_refitted=kind=='center_refit', scaler_refitted=False,
                     feature_model=cfg.get('online_feature_model') or cfg['resolved_components'].get('online_feature_model','student'),
                     actual_supervision='soft_q' if soft else 'hard_label',
                     soft_targets_used=soft, target_update_rate=cfg.get('online_target_update_rate',1.),
                     center_update_rate=cfg.get('center_update_rate',1.),
                     confirmed=bool(confirmed), cache=str(cache),
                     evidence='refresh_metrics + saved cache + epoch_audit version + frozen cache.batch/loss route'))
        observed.sort(key=lambda r:r['completed_epochs'])
        for i, e in enumerate(observed):
            end = observed[i+1]['first_training_epoch']-1 if i+1<len(observed) else 100
            start = e['first_training_epoch']
            used = list(range(start, end+1)) if start is not None else []
            e.update(last_training_epoch=end, complete_training_epochs=len(used),
                     optimization_steps=sum(int(metrics[k-1]['steps']) for k in used))
            events.append(e)
        centers = [e for e in observed if e['kind']=='center_refit' and e['confirmed']]
        mature = centers[2]['first_training_epoch']+9 if len(centers)>=3 else None
        if mature is not None and mature>100:
            mature=None
        best = read(run/'best_checkpoint.json')
        best_epoch = int(best['epoch'])
        snapshots = {int(p.name.split('_')[1]):str(p) for p in sorted((run/'refresh_snapshots').glob('epoch_*_before.pt'))}
        def weight_at(epoch):
            if epoch == best_epoch:
                path=run/'best_epoch_weights.pth'
                return str(path) if path.exists() else ''
            if epoch == 100:
                path=run/'last_epoch_weights.pth'
                return str(path) if path.exists() else ''
            return snapshots.get(epoch,'')
        available = sorted(set([best_epoch,100]+list(snapshots)))
        for epoch in range(1,101):
            used = [e for e in observed if e['confirmed'] and e['first_training_epoch']<=epoch]
            initial_epochs=min(epoch,observed[0]['first_training_epoch']-1) if observed else epoch
            checkpoints.append(dict(experiment=tag, checkpoint_epoch=epoch,
                 checkpoint=weight_at(epoch), weight_available=bool(weight_at(epoch)), center_refits_exposed=sum(e['kind']=='center_refit' for e in used),
                 target_updates_exposed=len(used), soft_updates_exposed=len(used) if soft else 0,
                 hard_updates_exposed=len(used) if not soft else 0,
                 assignment_only_updates_exposed=sum(e['kind']=='assignment_only' for e in used),
                 initial_target_epochs=initial_epochs,
                 initial_target_optimization_steps=sum(int(metrics[k-1]['steps']) for k in range(1,initial_epochs+1)),
                 mature_start=mature, protocol_B_eligible=bool(mature and epoch>=mature),
                 target_version_exposure=f'0:{initial_epochs}ep;'+ ';'.join(f"{e['completed_epochs']}:{max(0,min(epoch,e['last_training_epoch'])-e['first_training_epoch']+1)}ep" for e in used)))
        for protocol, start in [('A',1),('B',mature),('epoch100',100)]:
            if protocol=='B' and not online:
                continue
            candidates = [r for r in metrics if start and int(r['epoch'])>=start]
            selected = min(candidates,key=lambda r:float(r['val_loss'])) if candidates else None
            ep = int(selected['epoch']) if selected else None
            selections.append(dict(experiment=tag, protocol=protocol, start_epoch=start,
                 selected_epoch=ep, source_val_loss=float(selected['val_loss']) if selected else None,
                 exact_weight_available=bool(ep and weight_at(ep)),checkpoint=weight_at(ep) if ep else '',
                 rule='fixed epoch100' if protocol=='epoch100' else 'minimum source validation detection loss',
                 sparse_snapshot_selection=False))
        manifest[tag]=dict(name=run.name, original_run=str(run), original_source=str(source),
              original_config=str(run/'run_config.json'), online=online, soft=soft,
              selected_epoch=best_epoch,mature_start=mature, completed_epochs=100,
              saved_checkpoint_epochs=available, all_events_confirmed=all(e['confirmed'] for e in observed),
              retest_epoch100=tag in RETEST, reproduce=tag in REPRODUCE)
        full_rows.append(dict(experiment=tag, online=online,soft=soft,selected_epoch=best_epoch,
              mature_start=mature,center_refits=len(center_events),assignment_only_updates=len(assignments),
              all_events_confirmed=all(e['confirmed'] for e in observed),saved_checkpoint_epochs=','.join(map(str,available))))
    assert all(r['confirmed'] for r in events), 'Unconfirmed event: inspect audit before evaluation'
    for fixed, controls in [('T02',['T10','T19','T29','M01','M02','M04','M05','M06','C01','C02','C05','C07','C08','C10']),('T05',['T25'])]:
        metrics=csv_rows(runs[fixed]/'metrics/metrics_epoch.csv')
        windows=sorted(set(manifest[c]['mature_start'] for c in controls))
        for start in windows:
            selected=min([r for r in metrics if int(r['epoch'])>=start],key=lambda r:float(r['val_loss']))
            epoch=int(selected['epoch'])
            weight=str(runs[fixed]/'last_epoch_weights.pth') if epoch==100 else (str(runs[fixed]/'best_epoch_weights.pth') if epoch==manifest[fixed]['selected_epoch'] else '')
            selections.append(dict(experiment=fixed,protocol=f'B_time_matched_{start}',start_epoch=start,
                selected_epoch=epoch,source_val_loss=float(selected['val_loss']),exact_weight_available=bool(weight),checkpoint=weight,
                rule='minimum source validation detection loss in paired Online maturity window',sparse_snapshot_selection=False))
    write(ROOT/'experiment_manifest.json',manifest)
    write(ROOT/'locked_cohort.json',dict(epoch100=RETEST,reproduce=REPRODUCE,history_recovery=['C10','C08','C01','C02','C05','C07'],
          roi_extension=['C01','C02','C05','C07'],locked_before_new_test_metrics=True,
          complete_state_every_epoch=True,allowed_gpus=[0,1,4,5],seed=11))
    csv_write(ROOT/'refresh_event_log.csv',events)
    csv_write(ROOT/'checkpoint_exposure.csv',checkpoints)
    csv_write(ROOT/'historical_checkpoint_selection.csv',selections)
    csv_write(ROOT/'inventory.csv',full_rows)
    lines=['# Online有效暴露审计','',f'54组完整训练；{len(events)}条实际刷新事件均由冻结代码、缓存和逐轮版本记录核对。中心重拟合、固定中心赋值及软/硬监督分别计数。', '',
           '|实验|Online|所选轮|所选中心暴露次数|成熟起点|全程中心/额外赋值|', '|---|---|---:|---:|---:|---|']
    for r in full_rows:
        cp=next(c for c in checkpoints if c['experiment']==r['experiment'] and c['checkpoint_epoch']==r['selected_epoch'])
        lines.append(f"|{r['experiment']}|{r['online']}|{r['selected_epoch']}|{cp['center_refits_exposed']}|{r['mature_start']}|{r['center_refits']}/{r['assignment_only_updates']}|")
    lines+=['','成熟起点为第三次中心目标首次实际训练轮+9，覆盖10个完整epoch；不要求这10轮内保持同一个q。Fixed为0次更新，只作时间匹配。C10额外赋值不增加中心计数。刷新当时的epoch-end权重尚未使用刚生成的目标。', '',
            'checkpoint_exposure.csv覆盖每组全部1—100轮日志对应暴露并标注权重是否实际保存；historical_checkpoint_selection.csv先按完整源loss锁定A/B，缺失权重不以稀疏快照最优代替。T/M缺逐轮历史状态需补训，C10覆盖成熟窗口可精确回溯。']
    (ROOT/'online_exposure_audit.md').write_text('\n'.join(lines)+'\n')
    (ROOT/'experiment_inventory.md').write_text('# 历史产物盘点\n\n54组路径/配置/成熟窗口/实际可用权重轮次见experiment_manifest.json与inventory.csv。T01—T37/M01—M07只有best EMA、last EMA、最后完整训练状态；C01—C09另有best完整状态和25/35/...95前后快照；C10有25—99逐轮快照和100轮最后状态。未保存的历史权重不能由日志还原。\n\n每组原源码入口、训练配置和权重均指向原目录，只读复用。原始12组复现配方及17组末轮复测在locked_cohort.json锁定；本目录后续结果不能改变该名单。\n')
    cfg1=read(runs['T02']/'run_config.json');cfg2=read(runs['M04']/'run_config.json')
    diff={k:dict(T02=cfg1.get(k),M04=cfg2.get(k)) for k in cfg1.keys()|cfg2.keys() if cfg1.get(k)!=cfg2.get(k)}
    write(ROOT/'T02_M04_config_diff.json',diff)
    (ROOT/'task1_stage_report.md').write_text('# 任务1阶段报告\n\n54组盘点与事件审计完成，全部现有事件可核验实际生效轮。T02/M04的温度、原损失、数据/初始化一致；配置差异包括Online及其仅在Online使用的特征、日程/目标参数，另有运行ID/GPU等记录项。后续仅在新复制源码加入保存/暴露记录，并以短训练主状态回归检验。\n\n进入任务2：固定17组100轮复测，之后12组按历史配方保存逐轮完整状态复现。四未见域结果不选择复现组或成熟窗口。详见online_exposure_audit.md、refresh_event_log.csv、checkpoint_exposure.csv。\n')
    write(ROOT/'task1_completion.json',dict(complete=True,experiments=54,refresh_events=len(events),all_events_confirmed=True,
          source_only=True,training_jobs_started=0,unseen_metrics_read=False))
    print('EXPOSURE_AUDIT_COMPLETE',len(events),flush=True)


if __name__=='__main__':
    main()
