"""Summarize held-out source-country contrasts without selecting on original unseen AP."""
import statistics
from common import ROOT, read, write, csv_rows, csv_write


def main():
    plan = read(ROOT/'locked_plan.json')
    results = []
    for fold in plan['folds']:
        for method, name in plan['methods'].items():
            run = ROOT/'folds'/fold/'runs'/name
            assert read(run/'evaluation_complete.json')['complete']
            for selection in csv_rows(run/'checkpoint_selection.csv'):
                data = csv_rows(run/f"evaluation_epoch_{int(selection['selected_epoch']):03d}"/'summary.csv')
                assert len(data) == 7 and sum(int(d['images']) for d in data) == 9433
                by_country = {r['domain']: float(r['voc_map50']) for r in data}
                train_countries = [c for c in plan['folds'] if c != fold]
                results.append(dict(fold=fold, method=method, protocol=selection['protocol'],
                    selected_epoch=int(selection['selected_epoch']), source_val_loss=float(selection['source_val_loss']),
                    heldout_AP50=by_country[fold], training_country_mean=statistics.mean(by_country[c] for c in train_countries),
                    center_refits_exposed=int(selection['center_refits_exposed']),
                    target_updates_exposed=int(selection['target_updates_exposed'])))
    csv_write(ROOT/'fold_results.csv', results)
    pairs = []
    for fold in plan['folds']:
        for protocol in ['A', 'B', 'epoch100']:
            fixed = next(r for r in results if r['fold'] == fold and r['method'] == 'Fixed' and r['protocol'] == protocol)
            online = next(r for r in results if r['fold'] == fold and r['method'] == 'Online' and r['protocol'] == protocol)
            pairs.append(dict(fold=fold, protocol=protocol, Fixed_epoch=fixed['selected_epoch'],
                Online_epoch=online['selected_epoch'], Fixed_heldout_AP50=fixed['heldout_AP50'],
                Online_heldout_AP50=online['heldout_AP50'], delta_pp=100*(online['heldout_AP50']-fixed['heldout_AP50'])))
    csv_write(ROOT/'paired_fold_deltas.csv', pairs)
    a = [r for r in pairs if r['protocol'] == 'A']
    consistent = all(r['delta_pp'] > 0 for r in a)
    lines = ['# 三个真实源国留一验证', '',
             '六组100轮seed11完成，每组100份完整状态保留。主协议A只按两个训练国家内部源验证loss选检测EMA；B为实际暴露/同窗诊断。留出国家仅锁定后评估，原四未见域不用于此阶段决策。', '',
             '|留出国|协议|Fixed轮|Online轮|Fixed留出AP50/%|Online留出AP50/%|差值/百分点|',
             '|---|---|---:|---:|---:|---:|---:|']
    for r in pairs:
        lines.append(f"|{r['fold']}|{r['protocol']}|{r['Fixed_epoch']}|{r['Online_epoch']}|{100*r['Fixed_heldout_AP50']:.6f}|{100*r['Online_heldout_AP50']:.6f}|{r['delta_pp']:+.6f}|")
    online_a = [r for r in results if r['method'] == 'Online' and r['protocol'] == 'A']
    lines += ['', f"主协议A的三折平均配对差值={statistics.mean(r['delta_pp'] for r in a):+.6f}个百分点；三折均为正={consistent}。", '',
              '|留出国|Online A轮次|所选权重已生效中心更新次数|', '|---|---:|---:|']
    for r in online_a:
        lines.append(f"|{r['fold']}|{r['selected_epoch']}|{r['center_refits_exposed']}|")
    if all(r['center_refits_exposed'] == 0 for r in online_a):
        lines += ['', '三个Online主协议A所选权重均尚未使用首次刷新目标。A的配对差值反映源选权输出差异，不能解释为在线目标训练改善了所选模型的域不变特征。充分刷新作用应结合预登记B及100轮同窗结果，不据其AP切换主协议。']
    lines += ['',
              '各Fold初始国家×Cluster分布、NMI和代表图见folds/<country>/，刷新语义轨迹见各run/country_cluster_trajectory.csv。K=2簇若接近两个训练国家标签，应按统计如实解释，不能自动称为国家内部风格。', '',
              '按预登记条件，三折主协议均为正才考虑配对多seed；否则不扩当前配方的规模验证。B或100轮不替换主协议，四原始未见域不参与配置选择。']
    (ROOT/'leave_one_source_domain_out.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion.json', dict(complete=True, jobs=6, complete_epoch_states=600,
          all_primary_fold_deltas_positive=consistent, mean_primary_delta_pp=statistics.mean(r['delta_pp'] for r in a),
          all_primary_selected_online_exposed=all(r['center_refits_exposed'] > 0 for r in online_a),
          multi_seed_started=False, new_mechanisms_started=False))


if __name__ == '__main__':
    main()
