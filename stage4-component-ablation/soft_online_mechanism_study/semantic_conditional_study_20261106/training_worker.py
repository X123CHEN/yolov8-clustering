"""Complete the one fixed candidate, standard evaluation and source probe audit."""
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from common import ROOT, read, write

PYTHON='/data4/czh/anaconda3/envs/yolo_dg/bin/python'
STATS='/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage0-latent_domain_analysis/.venv/bin/python'
SUITE=ROOT/'model_validation'
SNAPSHOT=SUITE/'source_snapshot'
NAME='C01_online_class_conditional'
FOLDER=SUITE/NAME
CODEX='/data4/czh/.vscode-server/extensions/openai.chatgpt-26.1007.21434-linux-x64/bin/linux-x86_64/codex'
THREAD=os.environ.get('CODEX_THREAD_ID','01a1a5e5-e65f-7770-97c1-ea9bfc15230b')


def notify(label,message):
    path=SUITE/'notifications'/f'{label}.json'
    if path.exists() and read(path).get('returncode')==0:return
    prefix=f'潜在域语义研究后台通知。目录：{ROOT}。先读项目AGENTS.md、本目录实验计划.md和decision_report.md。'
    suffix=('本轮仅GPU4、5，启动前检查进程/用户/显存，不抢占。旧实验保留。'
        '仅一个类别条件ROI机制，FAB不修改，100轮seed11/源验证loss选EMA/标准七域。'
        '不按中途AP改方案，不扩网格，完成后汇总事实、限制与否定条件。')
    result=subprocess.run([CODEX,'queue','--thread',THREAD,'--message',prefix+message+suffix],capture_output=True,text=True)
    write(path,dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,thread=THREAD))


def idle_gpu():
    while True:
        query=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
        ps=subprocess.check_output(['ps','-eo','user,pid,args'],text=True)
        for gpu in [5,4]:
            row=next(line.split(', ') for line in query.splitlines() if int(line.split(',')[0])==gpu)
            active=[line for line in apps.splitlines() if line.split(',')[0]==row[1]]
            pids=[line.split(',')[1].strip() for line in active]
            owners=[line for line in ps.splitlines() if len(line.split())>1 and line.split()[1] in pids]
            if not active and int(row[2])<=100 and int(row[3])<=5:
                with (SUITE/'launch_checks.jsonl').open('a') as f:
                    f.write(json.dumps(dict(time=datetime.now().isoformat(),gpu=gpu,gpu_query=row,applications=active,owners=owners))+'\n')
                return gpu
        print('Authorized GPU4/5 busy; waiting for an idle card.',flush=True)
        time.sleep(60)


def run(label,command,gpu=False):
    env=os.environ.copy()
    env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    env['PYTHONPATH']=str(SNAPSHOT)
    chosen=idle_gpu() if gpu else None
    if gpu:env['CUDA_VISIBLE_DEVICES']=str(chosen)
    write(SUITE/'status.json',dict(phase=label,gpu=chosen,command=command,started=datetime.now().isoformat(),complete=False))
    with (ROOT/'logs'/f'{label}.log').open('a') as stream:
        process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        write(SUITE/f'{label}_process.json',dict(pid=process.pid,gpu=chosen,command=command))
        code=process.wait()
    if code:raise RuntimeError(f'{label} exited {code}; see logs/{label}.log')


def watch_training(stop):
    while not stop.wait(60):
        path=FOLDER/'metrics/metrics_epoch.csv'
        if path.exists():
            with path.open() as f: rows=list(csv.DictReader(f))
            if len(rows)>=50:
                notify('epoch050','C01已达到50轮。仅核验新增固定权重、类别条件输入/目标detach、刷新快照、既有梯度与源验证轨迹，保持原100轮训练，不启动其他候选。')
                return


def main():
    assert read(SUITE/'implementation_verification.json')['passed']
    assert read(SUITE/'startup_verification.json')['passed']
    assert read(SUITE/'weight_calibration.json')['conditional_weight']>0
    assert not (FOLDER/'run_config.json').exists(),'Formal candidate already exists; inspect status before any restart.'
    stop=threading.Event()
    watcher=threading.Thread(target=watch_training,args=(stop,),daemon=True);watcher.start()
    try:
        run('training',[PYTHON,str(SNAPSHOT/'train_components.py'),'--experiment',NAME,'--results_path',str(SUITE)],gpu=True)
        stop.set()
        run('evaluation',[PYTHON,'-m','new_experiments.component_ablation.evaluate','--weights',str(FOLDER/'best_epoch_weights.pth'),
            '--output',str(FOLDER/'testing'),'--experiment',NAME],gpu=True)
        run('candidate_features',[PYTHON,str(ROOT/'extract_roi.py'),'--experiment','C01'],gpu=True)
        run('candidate_probes',[STATS,str(ROOT/'analyze_features.py'),'--experiment','C01'])
        run('final_verification',[PYTHON,str(ROOT/'verify_final.py')])
        write(SUITE/'status.json',dict(phase='complete',complete=True,finished=datetime.now().isoformat(),report=str(ROOT/'final_results.md')))
        notify('completion','C01已完成100轮、标准七域评估和同协议源训练ROI探针，最终核验与final_results.md已生成。核验并向用户汇总T02/M04/C01，不追加参数搜索。')
    except Exception as error:
        stop.set()
        write(SUITE/'status.json',dict(phase='failed',complete=False,error=str(error),time=datetime.now().isoformat()))
        notify('failed',f'C01任务中断：{error}。检查现有状态及日志，保留有效产物，修复实际问题并接续，避免重复训练。')
        raise


if __name__=='__main__':main()
