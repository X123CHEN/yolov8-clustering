"""Report joint optimization batches under the active seven-domain target."""
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def rows(path):
    if not path.exists():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def atomic(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)


def report(suite):
    manifest = read(suite/'run_manifest.json')
    state = read(suite/'status.json')
    threshold = manifest['success_threshold']
    output = []
    for name, job in state['jobs'].items():
        folder = suite/name
        config = read(suite/'configs'/f'{name}.json')
        reference = Path(manifest['direct_references'][name])
        done = read(folder/'testing/completion.json')
        complete = done.get('images') == 9433 and done.get('domains_completed') == 7 and not done.get('smoke_test')
        actual = {r['domain']:r for r in rows(folder/'testing/summary.csv')}
        baseline = {r['domain']:r for r in rows(reference/'testing/summary.csv')}
        epoch = read(folder/'best_checkpoint.json').get('epoch')
        row = dict(experiment=name,reference=reference.name,gpu=config['gpu'],phase=job['phase'],
                   epochs_completed=len(rows(folder/'metrics/metrics_epoch.csv')),selected_epoch=epoch,
                   selected_online_exposure=bool(epoch and epoch>config['online_warmup_epochs']))
        for split,key in [('all7','domains'),('source3','source_domains'),('target4','target_domains')]:
            domains = manifest['evaluation'][key]
            value = sum(float(actual[d]['voc_map50']) for d in domains)/len(domains) if complete else None
            ref = sum(float(baseline[d]['voc_map50']) for d in domains)/len(domains)
            row.update({f'{split}_voc_map50':value,f'{split}_reference':ref,
                        f'{split}_delta_pp':None if value is None else (value-ref)*100})
        row['goal_reached'] = bool(complete and row['selected_online_exposure'] and row['all7_voc_map50']>=threshold)
        output.append(row)
    with (suite/'comparison.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(output[0]));writer.writeheader();writer.writerows(output)
    history = [Path(p) for p in manifest['historical_suites']]
    lines = ['# Soft与Online联合优化实验总览','',
             f'**当前持续目标：标准单视图七域等权VOC AP50≥{threshold*100:g}%。**',
             '100轮、seed11，最低源验证检测loss选择检测EMA；每组七域9433张。',
             '当前最高J02为41.0190%；目标率、强度和时点三批均未超过直接对照，第五批分离中心拟合温度与域监督温度。','',
             '|批次/实验|直接对照|GPU|特征 / 目标率 / 对抗倍数 / 首次刷新 / 拟合温度比|状态|轮数|选权轮|七域AP50/%|配对差/pp|',
             '|---|---|---:|---|---|---:|---:|---:|---:|']
    all_values = []
    for batch in history+[suite]:
        current = output if batch==suite else rows(batch/'comparison.csv')
        for item in current:
            config = read(batch/'configs'/f"{item['experiment']}.json")
            value = item['all7_voc_map50'];delta = item['all7_delta_pp']
            has_value = value not in (None,'')
            rendered = f'{100*float(value):.4f}' if has_value else '待完成'
            rendered_delta = f'{float(delta):+.4f}' if delta not in (None,'') else '—'
            if has_value:
                all_values.append((float(value),item['experiment'],str(batch)))
            batch_number = batch.name.split('_')[0]
            lines.append(f"|{batch_number}/{item['experiment'].split('_')[0]}|{item['reference'].split('_')[0]}|{config['gpu']}|{config['online_feature_model']} / {config['online_target_update_rate']} / {config['adversarial_weight']/0.014579329162945357:g}× / {config['online_warmup_epochs']} / {config.get('online_center_temperature_ratio',1):g}|{item['phase']}|{item['epochs_completed']}|{item['selected_epoch'] or '—'}|{rendered}|{rendered_delta}|")
    best = max(all_values) if all_values else None
    lines += ['', '第五批J17/J18相对J02、J19/J20相对J04，仅将中心拟合温度倍率1改为0.75/1.25；监督T0固定。',
              '固定初始目标、监督T0、r=0.5、2倍权重、S0、K=2、25/10日程及原检测/FAB；每组原初始化训练100轮。',
              '50轮和100轮节点检查；未到节点的普通自动续接不核查、不重复汇报。真实异常单独处理。',
              '单seed探索性搜索，七域参与方向选择；不按测试AP挑选epoch。', '',
              f'[第五批计划]({suite.name}/实验计划.md) · [第四批完整结论]({history[-1].name}/完整结论.md)','']
    path = suite.parent/'实验总览.md';temp = path.with_suffix('.md.tmp')
    temp.write_text('\n'.join(lines));temp.replace(path)
    reached = any(r['goal_reached'] for r in output)
    atomic(suite/'result_summary.json',dict(success_threshold=threshold,goal_reached=reached,results=output))
    atomic(suite.parent/'status.json',dict(status='goal_reached_pending_final_audit' if reached else 'active',
                                          success_threshold=threshold,active_suite=str(suite),
                                          batch_complete=state['complete'],best_observed=best))


if __name__ == '__main__':
    report(Path(__file__).resolve().parents[1])
