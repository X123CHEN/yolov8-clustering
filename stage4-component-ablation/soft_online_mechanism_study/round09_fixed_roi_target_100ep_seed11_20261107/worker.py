"""Run one matched control, then standard evaluation and fixed source probes."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from common import ROOT,read,write

REFERENCE=read(ROOT/'study_reference.json')
NAME=REFERENCE['name'];FOLDER=ROOT/NAME
PYTHON=REFERENCE['python'];STATS=REFERENCE['stats_python']
SNAPSHOT=ROOT/'source_snapshot'
THREAD='01a1a5e5-e65f-7770-97c1-ea9bfc15230b'
CODEX='/data4/czh/.vscode-server/extensions/openai.chatgpt-26.1007.21434-linux-x64/bin/linux-x86_64/codex'


def notify(label,message):
    path=ROOT/'notifications'/f'{label}.json'
    if path.exists() and read(path).get('returncode')==0:return
    text=(f'潜在域匹配对照后台通知。批次目录：{ROOT}。先读项目AGENTS.md、本批实验计划.md及源语义研究自动接续执行约定。'
          f'{message} 用户授权自主持续推进，50/100轮节点通知。仅使用0/1/4/5中启动前确认空闲的卡，不抢占。'
          '保留100轮seed11、最低源验证检测loss选检测EMA、标准单视图七域；不使用未见AP进行训练决策，不扩网格，FAB保持原实现。')
    result=subprocess.run([CODEX,'queue','--thread',THREAD,'--message',text],capture_output=True,text=True)
    write(path,dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,message=text))


def idle_gpu():
    while True:
        policy=read(Path(REFERENCE['shared_policy']))
        query=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
        ps=subprocess.check_output(['ps','-eo','user,pid,args'],text=True)
        for gpu in policy['gpu_preference']:
            assert gpu in policy['allowed_gpus']
            row=next(line.split(', ') for line in query.splitlines() if int(line.split(',')[0])==gpu)
            active=[line for line in apps.splitlines() if line.split(',')[0]==row[1]]
            pids=[line.split(',')[1].strip() for line in active]
            owners=[line for line in ps.splitlines() if len(line.split())>1 and line.split()[1] in pids]
            if not active and int(row[2])<=100 and int(row[3])<=5:
                with (ROOT/'launch_checks.jsonl').open('a') as f:
                    f.write(json.dumps(dict(time=datetime.now().isoformat(),gpu=gpu,query=row,applications=active,owners=owners,allowed=policy['allowed_gpus']))+'\n')
                return gpu
        time.sleep(60)


def run(label,command,gpu=False):
    env=os.environ.copy();env.update(PYTHONPATH=str(SNAPSHOT),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    chosen=idle_gpu() if gpu else None
    if gpu:env['CUDA_VISIBLE_DEVICES']=str(chosen)
    write(ROOT/'status.json',dict(phase=label,gpu=chosen,complete=False,started=datetime.now().isoformat(),command=command))
    with (ROOT/'logs'/f'{label}.log').open('a') as stream:
        process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        write(ROOT/'launches'/f'{label}.json',dict(pid=process.pid,gpu=chosen,command=command))
        code=process.wait()
    if code:raise RuntimeError(f'{label} exited {code}; see logs/{label}.log')


def watch(stop):
    while not stop.wait(60):
        file=FOLDER/'metrics/metrics_epoch.csv'
        if file.exists():
            import csv
            rows=list(csv.DictReader(file.open()))
            if len(rows)>=50:
                notify('epoch050','C03已达到50轮。核验固定ROI初始目标与动态Online图像目标、真实类别条件及固定权重、源验证轨迹、刷新与既有梯度，保持完整100轮训练，不按中途AP换方案。')
                return


def main():
    assert not (FOLDER/'run_config.json').exists(),'Formal control exists; inspect instead of starting twice.'
    write(ROOT/'worker_process.json',dict(pid=os.getpid(),started=datetime.now().isoformat()))
    stop=threading.Event()
    try:
        train=[PYTHON,str(SNAPSHOT/'train_components.py')]
        for label,directory,extra in [('check_replay','replay',[]),('check_refresh','refresh',['--smoke_refresh']),('check_target_routing','target_routing',['--smoke_refresh'])]:
            completion=ROOT/'checks'/directory/NAME/'completion.json'
            if completion.exists():
                saved=read(completion)
                assert saved['epochs_completed']==1 and saved['smoke_test']
            else:
                entry=[PYTHON,str(ROOT/'check_target_routing.py')] if directory=='target_routing' else train
                run(label,entry+['--experiment',NAME,'--results_path',str(ROOT/'checks'/directory),
                    '--smoke_steps','3','--num_workers','0']+extra,gpu=True)
        if not (ROOT/'implementation_verification.json').exists():
            run('verify_implementation',[PYTHON,str(ROOT/'verify_startup.py')])
        assert read(ROOT/'implementation_verification.json')['passed']
        threading.Thread(target=watch,args=(stop,),daemon=True).start()
        run('training',train+['--experiment',NAME,'--results_path',str(ROOT)],gpu=True)
        stop.set()
        run('evaluation',[PYTHON,'-m','new_experiments.component_ablation.evaluate','--weights',str(FOLDER/'best_epoch_weights.pth'),
            '--output',str(FOLDER/'testing'),'--experiment',NAME],gpu=True)
        run('source_features',[PYTHON,str(ROOT/'extract_roi.py'),'--experiment','C03'],gpu=True)
        run('source_probes',[STATS,str(ROOT/'analyze_features.py'),'--experiment','C03'])
        run('final_verification',[PYTHON,str(ROOT/'verify_report.py')])
        write(ROOT/'status.json',dict(phase='complete',complete=True,finished=datetime.now().isoformat(),report=str(ROOT/'实验结果.md')))
        notify('completion','C03完成100轮、七域与源特征探针，核验和实验结果.md已生成。分析C01/C03的ROI目标更新直接对照及M04/T02参照，依据源证据自主选择下一项机制，先查已有任务避免重复。')
    except Exception as error:
        stop.set()
        write(ROOT/'status.json',dict(phase='failed',complete=False,error=str(error),time=datetime.now().isoformat()))
        notify('failed',f'C03接续链中断：{error}。保留有效产物并自主修复，不重复已有训练。')
        raise


if __name__=='__main__':main()
