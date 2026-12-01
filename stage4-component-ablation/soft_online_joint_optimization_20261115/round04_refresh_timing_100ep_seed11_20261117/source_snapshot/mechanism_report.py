"""Report matched mechanism interventions without changing historical tuning records."""
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def rows(path):
    return list(csv.DictReader(path.open())) if path.exists() else []


def report(suite):
    state=read(suite/'status.json')
    baseline={r['experiment']:r for r in rows(suite/'baseline/comparison.csv')}
    manifest=read(suite/'run_manifest.json')
    results=[]
    for name,job in state['jobs'].items():
        cfg=read(suite/'configs'/f'{name}.json');folder=suite/name
        testing=read(folder/'testing/completion.json')
        complete=job['phase']=='complete' and testing.get('images')==9433 and testing.get('domains_completed')==7 and not testing.get('smoke_test')
        metrics={r['domain']:r for r in rows(folder/'testing/summary.csv')}
        row=dict(experiment=name,gpu=job['gpu'],phase=job['phase'],epochs_completed=len(rows(folder/'metrics/metrics_epoch.csv')),
                 reference=cfg['reference_experiment'],selected_epoch=read(folder/'best_checkpoint.json').get('epoch'))
        for split,domains in [('all7',manifest['evaluation']['domains']),('source3',manifest['evaluation']['source_domains']),('target4',manifest['evaluation']['target_domains'])]:
            for metric in ['voc_map50','coco_map50','coco_map50_95']:
                row[f'{split}_{metric}']=sum(float(metrics[d][metric]) for d in domains)/len(domains) if complete else None
            row[f'{split}_delta_pp']=(row[f'{split}_voc_map50']-float(baseline[row['reference']][f'{split}_voc_map50']))*100 if complete else None
        row['goal_reached']=bool(complete and row['all7_voc_map50']>=.41)
        results.append(row)
    with (suite/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    text=['# 固定实际温度匹配实验','','每组仅关闭动态温度；FAB保持原配置。100轮seed11，最低源验证检测loss选检测EMA，七域9433张。',
          '', '| 实验 | GPU | 对照 | 状态 | 轮数 | 七域AP50/% | 配对差/pp |', '|---|---:|---|---|---:|---:|---:|']
    for r in results:
        ap='待完成' if r['all7_voc_map50'] is None else f"{100*r['all7_voc_map50']:.6f}"
        delta='待完成' if r['all7_delta_pp'] is None else f"{r['all7_delta_pp']:+.6f}"
        text.append(f"| {r['experiment']} | {r['gpu']} | {r['reference']} | {r['phase']} | {r['epochs_completed']} | {ap} | {delta} |")
    text+=['','诊断依据与否定条件见[实验计划](实验计划.md)，诊断报告见[diagnosis_report](diagnosis_report.md)。']
    (suite/'实验对比.md').write_text('\n'.join(text)+'\n')
    (suite.parent/'实验总览.md').write_text('\n'.join(text)+'\n')
