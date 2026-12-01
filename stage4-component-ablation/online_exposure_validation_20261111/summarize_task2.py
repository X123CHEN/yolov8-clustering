"""Combine source-locked A/B/100 results and exact historical recoveries."""
from pathlib import Path
import statistics
from common import ROOT, read, write, csv_rows, csv_write


def result_rows(tag,selection,evaluation,origin):
    data=csv_rows(evaluation/'summary.csv')
    assert len(data)==7 and sum(int(r['images']) for r in data)==9433
    source={'India','Japan','United_States'}
    result=[]
    for split,names in [('all7',{r['domain'] for r in data}),('source3',source),('target4',{r['domain'] for r in data}-source)]:
        result.append(dict(experiment=tag,origin=origin,protocol=selection['protocol'],
             selected_epoch=int(selection['selected_epoch']),source_val_loss=float(selection['source_val_loss']),
             start_epoch=int(selection['start_epoch']),split=split,
             voc_map50=statistics.mean(float(r['voc_map50']) for r in data if r['domain'] in names),
             checkpoint=selection['checkpoint'],evaluation=str(evaluation)))
    return result


def main():
    cohort=read(ROOT/'locked_cohort.json')
    results=[]
    for tag in cohort['reproduce']:
        folder=ROOT/'reproductions'/tag
        assert read(folder/'evaluation_complete.json')['complete']
        for row in csv_rows(folder/'checkpoint_selection.csv'):
            evaluation=folder/f"evaluation_epoch_{int(row['selected_epoch']):03d}"
            if (evaluation/'reused_evaluation.json').exists():
                evaluation=Path(read(evaluation/'reused_evaluation.json')['evaluation'])
            results+=result_rows(tag,row,evaluation,'reproduction_seed11')
    manifest=read(ROOT/'experiment_manifest.json')
    history=csv_rows(ROOT/'historical_checkpoint_selection.csv')
    for tag in cohort['history_recovery']:
        for protocol in ['A','B','epoch100']:
            row=next(r for r in history if r['experiment']==tag and r['protocol']==protocol)
            if protocol=='A':evaluation=Path(manifest[tag]['original_run'])/'testing'
            elif protocol=='epoch100':evaluation=ROOT/'epoch100_retest'/tag
            else:evaluation=ROOT/'history_recovery'/tag/'protocol_B'
            results+=result_rows(tag,row,evaluation,'historical_exact_recovery')
    csv_write(ROOT/'checkpoint_selection.csv',results)
    lines=['# 全程、成熟阶段与末轮选权比较','',
           '每项checkpoint均先依据完整源验证loss及实际暴露锁定，之后标准单视图七域。Fixed的B为对应Online时间匹配窗口，不是Online暴露。历史精确回溯与本轮seed11复现分别报告，后者不是新增独立seed。','',
           '|实验|来源|协议|选权轮|源验证loss|七域/%|源三域/%|未见四域/%|','|---|---|---|---:|---:|---:|---:|---:|']
    keys=sorted({(r['experiment'],r['origin'],r['protocol']) for r in results})
    for tag,origin,protocol in keys:
        group={r['split']:r for r in results if (r['experiment'],r['origin'],r['protocol'])==(tag,origin,protocol)}
        r=group['all7']
        lines.append(f"|{tag}|{origin}|{protocol}|{r['selected_epoch']}|{r['source_val_loss']:.9f}|{100*r['voc_map50']:.6f}|{100*group['source3']['voc_map50']:.6f}|{100*group['target4']['voc_map50']:.6f}|")
    lines+=['','数据边界：四未见域未参与选权、成熟窗口、参数或本轮复现名单。不能由某个最佳测试点反选方法；已锁定代表方案存在历史探索偏差，单seed差异须保留不确定性。', '',
            '下一步须先分析成熟Online与时间匹配Fixed的配对结果及源侧证据，形成next_mechanism_decision.md后，才按预登记条件决定任务3真实源国LODO与任务4多seed；不自动增加Teacher/可靠性/频次网格。全部逐轮完整状态保留，FAB未修改。']
    (ROOT/'checkpoint_selection_comparison.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'task2_completion.json',dict(complete=True,reproduced_models=len(cohort['reproduce']),
          history_recovered_models=len(cohort['history_recovery']),complete_epoch_states_per_reproduction=100,
          report=str(ROOT/'checkpoint_selection_comparison.md'),task3_started=False))


if __name__=='__main__':
    main()
