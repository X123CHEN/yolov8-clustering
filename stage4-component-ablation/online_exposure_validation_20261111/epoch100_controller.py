"""Evaluate the pre-registered historical epoch100 cohort in parallel."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import os
import statistics
from common import ROOT, PYTHON, read, write, csv_rows, csv_write
from runtime import run_gpu, notify


def one(tag):
    item=read(ROOT/'experiment_manifest.json')[tag]
    from pathlib import Path
    run=Path(item['original_run'])
    out=ROOT/'epoch100_retest'/tag
    if not (out/'completion.json').exists():
        run_gpu('epoch100_'+tag,[PYTHON,str(ROOT/'evaluate_state.py'),'--tag',tag,
                '--checkpoint',str(run/'last_epoch_weights.pth'),'--output',str(out)])
    done=read(out/'completion.json')
    assert done['images']==9433 and done['domains_completed']==7 and not done['smoke_test']
    current=csv_rows(out/'summary.csv')
    old=csv_rows(run/'testing/summary.csv')
    for r in current:
        previous=next(x for x in old if x['domain']==r['domain'])
        assert r['images']==previous['images']
    def macro(rows,domainset):
        return statistics.mean(float(r['voc_map50']) for r in rows if r['domain'] in domainset)
    source={'India','Japan','United_States'}
    unseen={r['domain'] for r in current}-source
    return [dict(experiment=tag,split=split,old_best_epoch=item['selected_epoch'],new_epoch=100,
                 old_best_ap=macro(old,domains),epoch100_ap=macro(current,domains),
                 delta_pp=100*(macro(current,domains)-macro(old,domains)))
            for split,domains in [('all7',source|unseen),('source3',source),('target4',unseen)]]


def main():
    assert read(ROOT/'task1_completion.json')['complete']
    write(ROOT/'epoch100_controller.json',dict(pid=os.getpid(),started=datetime.now().isoformat()))
    try:
        cohort=read(ROOT/'locked_cohort.json')['epoch100']
        result=[]
        write(ROOT/'status.json',dict(phase='historical_epoch100_evaluation',complete=False,cohort=cohort))
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures={pool.submit(one,tag):tag for tag in cohort}
            for future in as_completed(futures):
                result.extend(future.result())
                csv_write(ROOT/'epoch100_comparison.csv',sorted(result,key=lambda r:(r['experiment'],r['split'])))
        lines=['# 历史第100轮固定终点评价','',
               '17组名单在新测试前锁定。每组9433张标准单视图，与原best保持相同七域/图像/指标口径；末轮不是best，不按该结果增删复现组。','',
               '|实验|原best轮|原best七域/%|100轮七域/%|差/pp|','|---|---:|---:|---:|---:|']
        for r in sorted(result,key=lambda r:r['experiment']):
            if r['split']=='all7':
                lines.append(f"|{r['experiment']}|{r['old_best_epoch']}|{100*r['old_best_ap']:.6f}|{100*r['epoch100_ap']:.6f}|{r['delta_pp']:+.6f}|")
        lines+=['','源三域/未见四域及逐域见epoch100_comparison.csv和各组summary.csv。原best与固定末轮回答不同问题；成熟窗口最低源loss仍需逐轮权重回溯或补训。', '',
                '进入已登记保存功能回归与12组主干复现；候选及顺序保持locked_cohort.json，不依新测试AP调整。']
        (ROOT/'epoch100_stage_report.md').write_text('\n'.join(lines)+'\n')
        write(ROOT/'epoch100_completion.json',dict(complete=True,experiments=len(cohort),images_per_model=9433,report=str(ROOT/'epoch100_stage_report.md')))
        write(ROOT/'status.json',dict(phase='epoch100_complete_ready_for_reproduction',complete=False))
        notify('epoch100_complete','任务1审计和17组历史100轮标准七域复测完成。核验epoch100_stage_report.md和epoch100_comparison.csv；按已锁定12组主干复现自动接续，不用本轮未见AP改名单。先查reproduction_controller.json、launches及进程，避免重复。')
    except Exception as e:
        write(ROOT/'status.json',dict(phase='epoch100_failed',complete=False,error=str(e)))
        notify('epoch100_failed_'+str(os.getpid()),str(e)+'。保留已完成模型/域，修复缺失步骤，不重新评估完成项。')
        raise


if __name__=='__main__':
    main()
