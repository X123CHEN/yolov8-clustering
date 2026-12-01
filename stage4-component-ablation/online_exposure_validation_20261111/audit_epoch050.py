"""Audit immutable first-50-epoch products without evaluating new test checkpoints."""
import argparse
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
from common import ROOT, read, write, jsonl, csv_rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',required=True)
    tag=parser.parse_args().tag
    item=read(ROOT/'experiment_manifest.json')[tag]
    run=ROOT/'reproductions'/tag/item['name']
    report=ROOT/'reproductions'/tag/'epoch050_audit.json'
    if report.exists() and read(report).get('passed'):
        print('ALREADY_AUDITED',tag,flush=True)
        return
    cfg=read(run/'run_config.json')
    old=read(item['original_config'])
    for key in ['epochs','seed','total_batch_size','temperature','temperature_mode',
                'adversarial_weight','triplet_weight','online_clustering','soft_assignment']:
        assert cfg.get(key)==old.get(key),(tag,key)
    assert cfg['epochs']==100 and cfg['seed']==11 and cfg['total_batch_size']==12
    metrics=csv_rows(run/'metrics/metrics_epoch.csv')[:50]
    trace=jsonl(run/'checkpoint_exposure.jsonl')[:50]
    audit=jsonl(run/'epoch_audit.jsonl')[:50]
    assert len(metrics)==len(trace)==len(audit)==50
    assert [int(r['epoch']) for r in metrics]==list(range(1,51))
    assert all(r['complete_epoch'] and r['FAB_initial_group_preserved'] for r in trace)
    files=[run/'epochs'/f'epoch_{e:03d}.pt' for e in range(1,51)]
    assert all(p.is_file() and p.stat().st_size>150*1024**2 for p in files)
    assert len({p.stat().st_ino for p in files})==50
    state=torch.load(files[-1],map_location='cpu')
    required=['model','ema','ema_updates','optimizer','discriminators','critic_optimizers',
              'torch_rng','cuda_rng','numpy_rng','python_rng','loader_generator_rng',
              'global_step','scheduler','exposure_record','source_validation_loss','fixed_scaler']
    assert all(key in state for key in required)
    steps=sum(int(r['steps']) for r in metrics)
    assert state['epoch']==50 and state['global_step']==state['ema_updates']==steps
    assert state['source_validation_loss']==float(metrics[-1]['val_loss'])
    assert state['exposure_record']=={k:v for k,v in trace[-1].items() if k in state['exposure_record']}
    events=[e for e in jsonl(run/'effective_refresh_events.jsonl') if e['first_training_epoch']<=50]
    if cfg['online_clustering']:
        for event in events:
            first=event['first_training_epoch']
            assert audit[first-1]['last_refresh_epoch']==event['completed_epochs']
            assert float(audit[first-1]['refresh_time_s'])>0
        version=trace[-1]['center_version']
        assert state['latent_domain']['last_refresh_epoch']==version
        cached=np.load(run/'domain_cache'/f'epoch_{version:03d}.npz')
        for key in ['soft','hard','centers']:
            assert np.array_equal(state['latent_domain'][key],cached[key]),key
    if state['fixed_scaler'] is not None:
        initial=np.load(run/'initial_scaler.npz')
        for key in ['mean','scale']:
            assert np.array_equal(state['fixed_scaler'][key],initial[key]),key
    historical=csv_rows(__import__('pathlib').Path(item['original_run'])/'metrics/metrics_epoch.csv')[:50]
    keys=['train_loss','val_loss','map_50','loss_yolo','loss_triplet','loss_generator']
    differences={k:max(abs(float(a[k])-float(b[k])) for a,b in zip(metrics,historical)) for k in keys}
    best=min(metrics,key=lambda r:float(r['val_loss']))
    result=dict(passed=True,experiment=tag,completed_epochs_audited=50,
         full_epoch_states=50,distinct_epoch_inodes=50,total_state_GiB=sum(p.stat().st_size for p in files)/1024**3,
         representative_complete_state=str(files[-1]),required_complete_state_fields=required,
         global_steps=steps,events=events,exposure_epoch50=trace[-1],
         prefix_selected_epoch=int(best['epoch']),prefix_selected_loss=float(best['val_loss']),
         source_metric_max_absolute_difference_vs_historical=differences,
         source_prefix_exact=all(v==0 for v in differences.values()),
         new_unseen_AP_read=False,optimizer_updates_by_audit=0,
         decision='continue original 100-epoch training; no parameter or checkpoint-selection change')
    write(report,result)
    lines=[f'# {tag}第50轮源核验','',
        '1—50轮完整训练状态全部存在，50个独立inode；第50轮状态包含Student、检测EMA、判别器、优化器、随机状态、数据加载器generator、固定标准化参数与目标版本。仅CPU读取不可变历史状态，未启动额外模型评估。','',
        f"累计优化{steps}步；前50轮最低源验证loss在第{best['epoch']}轮，为{float(best['val_loss']):.9f}。第50轮loss={float(metrics[-1]['val_loss']):.9f}。",
        f"实际中心更新事件：{[(e['completed_epochs'],e['first_training_epoch']) for e in events]}（完成轮，首次使用轮）。",
        (f"第50轮成熟资格={trace[-1]['mature_eligible']}，成熟候选起点={trace[-1]['mature_start']}。满足候选资格不等于确定B最优；100轮完整训练后按合格窗口源loss选权。" if cfg['online_clustering'] else
         'Fixed不计Online暴露；后期B使用对应Online的实际成熟起点作时间匹配，100轮训练后按各匹配窗口源loss选权。'),
        f"与历史同配方前50轮源指标最大差：{differences}。精确一致={result['source_prefix_exact']}。",'',
        '继续原100轮训练，FAB、源选权A/B/100与既定队列保持。当前阶段不选择新的未见域测试权重，不读取未见AP调参，不删除权重。']
    (report.parent/'epoch050_audit.md').write_text('\n\n'.join(lines)+'\n')
    print('EPOCH050_AUDIT_PASSED',tag,'full_states=50','steps=',steps,'mature_start=',trace[-1]['mature_start'],flush=True)


if __name__=='__main__':
    main()
