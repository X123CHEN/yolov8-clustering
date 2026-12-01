"""Report paired joint-component experiments using the standard seven-domain metric."""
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


def report(suite):
    manifest = read(suite / 'run_manifest.json')
    state = read(suite / 'status.json')
    output = []
    for name, job in state['jobs'].items():
        folder = suite / name
        config = read(suite / 'configs' / f'{name}.json')
        reference = Path(manifest['direct_references'][name])
        done = read(folder / 'testing/completion.json')
        complete = done.get('images') == 9433 and done.get('domains_completed') == 7 and not done.get('smoke_test')
        actual = {r['domain']: r for r in rows(folder / 'testing/summary.csv')}
        baseline = {r['domain']: r for r in rows(reference / 'testing/summary.csv')}
        epoch = read(folder / 'best_checkpoint.json').get('epoch')
        row = dict(experiment=name, reference=reference.name, gpu=config['gpu'], phase=job['phase'],
                   epochs_completed=len(rows(folder / 'metrics/metrics_epoch.csv')), selected_epoch=epoch,
                   selected_online_exposure=bool(epoch and epoch > config['online_warmup_epochs']))
        for split, key in [('all7', 'domains'), ('source3', 'source_domains'), ('target4', 'target_domains')]:
            domains = manifest['evaluation'][key]
            value = sum(float(actual[d]['voc_map50']) for d in domains)/len(domains) if complete else None
            ref = sum(float(baseline[d]['voc_map50']) for d in domains)/len(domains)
            row.update({f'{split}_voc_map50': value, f'{split}_reference': ref,
                        f'{split}_delta_pp': None if value is None else (value-ref)*100})
        row['goal_reached'] = bool(complete and row['selected_online_exposure'] and row['all7_voc_map50'] >= .41)
        output.append(row)
    with (suite / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader(); writer.writerows(output)
    lines = ['# Soft与Online联合优化实验总览', '',
             '目标：标准单视图七域等权VOC AP50≥41%；100轮、seed11，源验证最低检测loss选检测EMA。',
             '首批只改变在线中心拟合：硬K-means → 固定T0的软归属加权中心。GPU4/5/6/7各一组。', '',
             '|实验|直接对照|GPU|特征 / 目标率|状态|轮数|选权轮|七域AP50/%|配对差/pp|',
             '|---|---|---:|---|---|---:|---:|---:|---:|']
    for row in output:
        c = read(suite / 'configs' / f"{row['experiment']}.json")
        value = '待完成' if row['all7_voc_map50'] is None else f"{100*row['all7_voc_map50']:.4f}"
        delta = '—' if row['all7_delta_pp'] is None else f"{row['all7_delta_pp']:+.4f}"
        lines.append(f"|{row['experiment'].split('_')[0]}|{row['reference'].split('_')[0]}|{row['gpu']}|{c['online_feature_model']} / {c['online_target_update_rate']}|{row['phase']}|{row['epochs_completed']}|{row['selected_epoch'] or '—'}|{value}|{delta}|")
    lines += ['', '历史参照：T02 Soft Fixed 40.9583%；T19 Soft Online 40.8567%；M04 Soft Online 40.8725%。',
              '本批直接对照：M04 40.8725%；M01 40.6164%；M06 40.6430%；M02 40.7424%。',
              '50轮检查训练和实际目标更新；100轮评估后自主分析并安排下一批。刷新前所选权重不计作新机制达标。',
              '这是单seed探索性优化；七域被用于持续搜索，不作为独立泛化验证。', '',
              '[首批计划](round01_soft_centers_100ep_seed11_20261115/实验计划.md)', '']
    path = suite.parent / '实验总览.md'
    temporary = path.with_suffix('.md.tmp')
    temporary.write_text('\n'.join(lines)); temporary.replace(path)
    (suite / 'result_summary.json').write_text(json.dumps(dict(goal_reached=any(r['goal_reached'] for r in output), results=output),ensure_ascii=False,indent=2)+'\n')


if __name__ == '__main__':
    report(Path(__file__).resolve().parents[1])
