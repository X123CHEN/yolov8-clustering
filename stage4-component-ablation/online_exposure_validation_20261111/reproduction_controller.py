"""After fixed-endpoint reporting, reproduce locked recipes with complete epoch states."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
import os
import subprocess
import time
from common import ROOT, PYTHON, read, write, csv_rows
from runtime import run_gpu, notify
from select_checkpoints import select


def check_job(tag,kind,preferred_gpu=None):
    item=read(ROOT/'experiment_manifest.json')[tag]
    folder=ROOT/'checks'/tag/kind
    if (folder/item['name']/'completion.json').exists():
        return read(ROOT/'launches'/f'preservation_{tag}_{kind}.json')['gpu']
    source=Path(item['original_source']) if kind=='original' else ROOT/'sources'/tag
    return run_gpu(f'preservation_{tag}_{kind}',[PYTHON,str(source/'train_components.py'),
            '--experiment',item['name'],'--results_path',str(folder),
            '--smoke_steps','3','--smoke_epochs','2','--num_workers','0'],preferred_gpu=preferred_gpu)


def check_pair(tag):
    gpu=check_job(tag,'original')
    check_job(tag,'preserved',gpu)


def run_checked_cpu(script):
    subprocess.run([PYTHON,str(ROOT/script)],cwd=ROOT,check=True)


def evaluate_selection(tag,rows):
    by_epoch={r['selected_epoch']:r for r in rows}
    for epoch,row in sorted(by_epoch.items()):
        out=ROOT/'reproductions'/tag/f'evaluation_epoch_{epoch:03d}'
        if not (out/'completion.json').exists() and not (out/'reused_evaluation.json').exists():
            from reuse_evaluation import reuse
            if reuse(tag,row['checkpoint'],out):
                continue
            run_gpu(f'reproduction_{tag}_eval{epoch:03d}',[PYTHON,str(ROOT/'evaluate_state.py'),
                    '--tag',tag,'--checkpoint',row['checkpoint'],'--output',str(out),'--epoch',str(epoch)])
        done=read(Path(read(out/'reused_evaluation.json')['evaluation'])/'completion.json') if (out/'reused_evaluation.json').exists() else read(out/'completion.json')
        assert done['images']==9433 and done['domains_completed']==7
    write(ROOT/'reproductions'/tag/'evaluation_complete.json',dict(complete=True,epochs=sorted(by_epoch),
          images_per_checkpoint=9433,complete_epoch_states=100))


def one(tag):
    item=read(ROOT/'experiment_manifest.json')[tag]
    folder=ROOT/'reproductions'/tag
    run=folder/item['name']
    if (folder/'evaluation_complete.json').exists():
        return
    def monitor(process):
        while process.poll() is None:
            file=run/'epoch050_saved.json'
            if file.exists():
                notify(tag+'_epoch050',f'{tag}复现达到50轮且完整状态已保存。核验reproductions/{tag}的源loss/暴露与epochs目录完整性，保持100轮原训练。不要根据中途AP更换方案，其他复现按锁定队列进行。')
                return
            time.sleep(60)
    if not (run/'completion.json').exists():
        command=[PYTHON,str(ROOT/'sources'/tag/'train_components.py'),'--experiment',item['name'],'--results_path',str(folder)]
        if (run/'training_state.pt').exists():
            command+=['--resume']
        write(folder/'job_status.json',dict(phase='training',complete=False))
        run_gpu('reproduce_'+tag,command,monitor=monitor)
    rows=select(tag)
    write(folder/'job_status.json',dict(phase='locked_selection_evaluation',complete=False))
    evaluate_selection(tag,rows)
    write(folder/'job_status.json',dict(phase='complete',complete=True))
    notify(tag+'_complete',f'{tag}复现100轮、逐轮完整状态及源锁定A/B/100标准七域评估完成。核验reproductions/{tag}/checkpoint_selection.csv和evaluation_complete.json；继续已锁定其余实验，不按本组未见AP改队列。')


def recover_history(tag):
    rows=[r for r in csv_rows(ROOT/'historical_checkpoint_selection.csv') if r['experiment']==tag and r['protocol']=='B']
    assert len(rows)==1 and rows[0]['exact_weight_available']=='True'
    row=rows[0]
    checkpoint=Path(row['checkpoint'])
    assert checkpoint.exists()
    out=ROOT/'history_recovery'/tag/'protocol_B'
    write(ROOT/'history_recovery'/tag/'selection_locked.json',dict(complete=True,selection=row,
          source_loss_selected_before_new_metrics=True,retraining_required=False))
    if not (out/'completion.json').exists():
        run_gpu('history_B_'+tag,[PYTHON,str(ROOT/'evaluate_state.py'),'--tag',tag,'--checkpoint',str(checkpoint),'--output',str(out),'--epoch',row['selected_epoch']])
    assert read(out/'completion.json')['images']==9433


def main():
    write(ROOT/'reproduction_controller.json',dict(pid=os.getpid(),started=datetime.now().isoformat()))
    failure_announced=False
    try:
        while not (ROOT/'epoch100_completion.json').exists():
            time.sleep(60)
        assert read(ROOT/'epoch100_completion.json')['complete']
        write(ROOT/'status.json',dict(phase='preservation_regression',complete=False))
        if not (ROOT/'preservation_verification.json').exists():
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures=[pool.submit(check_pair,t) for t in ['T02','T05','M04','C08']]
                for f in as_completed(futures):f.result()
            run_checked_cpu('verify_preservation.py')
        assert read(ROOT/'preservation_verification.json')['passed']
        write(ROOT/'status.json',dict(phase='full_state_reproductions',complete=False,
              experiments=read(ROOT/'locked_cohort.json')['reproduce']))
        cohort=read(ROOT/'locked_cohort.json')
        jobs=[('reproduce',t) for t in cohort['reproduce'][:2]]+[('history',t) for t in cohort['history_recovery']]+[('reproduce',t) for t in cohort['reproduce'][2:]]
        failures=[]
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures={pool.submit(one if kind=='reproduce' else recover_history,tag):(kind,tag) for kind,tag in jobs}
            for future in as_completed(futures):
                try:future.result()
                except Exception as e:
                    kind,tag=futures[future]
                    write(ROOT/('reproductions' if kind=='reproduce' else 'history_recovery')/tag/'job_status.json',dict(phase='failed',complete=False,error=str(e)))
                    notify(tag+'_failed_'+str(os.getpid()),f'{tag}接续中断：{e}。仅修复该组，其他队列继续；不要重启仍活跃的总控制器。保留逐轮完整状态和完成评估。')
                    failure_announced=True
                    failures.append((kind,tag))
        unresolved=[(kind,tag) for kind,tag in failures if not
                    ((ROOT/'reproductions'/tag/'evaluation_complete.json').exists() if kind=='reproduce'
                     else (ROOT/'history_recovery'/tag/'protocol_B/completion.json').exists())]
        if unresolved:
            raise RuntimeError(f'Unresolved jobs: {unresolved}; see per-job status')
        run_checked_cpu('summarize_task2.py')
        write(ROOT/'status.json',dict(phase='task2_complete_decision_required',complete=True,
              report=str(ROOT/'checkpoint_selection_comparison.md')))
        notify('task2_complete','任务2全部锁定复现与A/B/100评估完成。先读checkpoint_selection_comparison.md和checkpoint_selection.csv，核验12组逐轮完整状态、历史成熟回溯及匹配窗口；依据预登记条件分析是否启动任务3真实源国LODO，不能直接扩新机制或未见AP选参数。')
    except Exception as e:
        write(ROOT/'status.json',dict(phase='reproduction_pipeline_failed',complete=False,error=str(e)))
        if not failure_announced:
            notify('reproduction_pipeline_failed_'+str(os.getpid()),f'复现接续链中断：{e}。查logs及各组job_status，保留完成产物，仅修复实际缺失步骤。')
        raise


if __name__=='__main__':
    main()
