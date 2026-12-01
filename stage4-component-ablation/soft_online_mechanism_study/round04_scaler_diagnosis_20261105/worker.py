"""Resume source-feature extraction on free authorized GPUs, then compare scalers."""
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parent.parent
SUITE=ROOT/'round04_scaler_diagnosis_20261105'
THREAD='01a1a5e5-e65f-7770-97c1-ea9bfc15230b'
CODEX='/data4/czh/.vscode-server/extensions/openai.chatgpt-26.1007.21434-linux-x64/bin/linux-x86_64/codex'
OUT=SUITE/'notifications'
OUT.mkdir(exist_ok=True)


def notify(label,message):
    path=OUT/f'{label}.json'
    if path.exists() and json.loads(path.read_text()).get('returncode')==0:
        return True
    prefix=f'机制实验后台通知。批次目录：{SUITE}。先读项目AGENTS.md及机制目录的实验计划.md、diagnosis_report.md。'
    suffix=('用户已授权按既定计划自主持续推进，无需逐项确认，尽量减少GPU0/1/6/7空闲；'
            'FAB暂不验证或修改。每次启动前重新检查进程/用户/显存，仅用授权四卡中空闲卡，不抢占。'
            '全部新结果留在soft_online_mechanism_study。保持100轮seed11、源验证检测loss选检测EMA和标准七域评估；'
            '不按中途AP换方案、不扩大无依据网格。优先依据已完成诊断选择单项机制，区分事实与假设。'
            '一次性事件通知即可，不进行模型高频轮询。')
    result=subprocess.run([CODEX,'queue','--thread',THREAD,'--message',prefix+message+suffix],capture_output=True,text=True)
    path.write_text(json.dumps(dict(thread=THREAD,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr),ensure_ascii=False,indent=2)+'\n')
    print(label,result.returncode,flush=True)
    return result.returncode==0



import csv
import fcntl
import io
import os
from datetime import datetime
PYTHON='/data4/czh/anaconda3/envs/yolo_dg/bin/python'
SKLEARN=str(SUITE.parents[2]/'stage0-latent_domain_analysis/.venv/bin/python')
lock=(SUITE/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
state=json.loads((SUITE/'status.json').read_text());assert state['phase'] in ('prepared','waiting_gpu')
def update(phase,**values):
    state.update(phase=phase,worker_pid=os.getpid(),updated_at=datetime.now().astimezone().isoformat(),**values)
    tmp=SUITE/'status.tmp';tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n');tmp.replace(SUITE/'status.json')
def choose_gpu(tag):
    for attempt in range(2):
        gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True)
        ps=subprocess.check_output(['ps','-eo','user,pid,ppid,args'],text=True)
        (SUITE/'launch_logs'/f'{tag}_gpu_before_{os.getpid()}_{attempt}.txt').write_text(gpus+'\n'+apps+'\n'+ps)
        cards={int(row[0]):row for row in csv.reader(io.StringIO(gpus))}
        for gpu in [0,1,6,7]:
            card=cards[gpu]
            if int(card[2])<100 and int(card[3])==0 and card[1].strip() not in apps:
                return gpu
        # Utilization covers a sampling interval and can outlast an exited process.
        if attempt==0:
            time.sleep(2)
    return None
try:
    env=os.environ.copy();env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    for tag in ['M01','M04']:
        completed=SUITE/'results/features'/tag/'completion.json'
        if completed.exists():
            done=json.loads(completed.read_text())
            assert done['experiment']==tag and done['checkpoints']==2 and done['images_per_checkpoint']==12742
            continue
        gpu=choose_gpu(tag)
        if gpu is None:
            update('waiting_gpu',experiment=tag,child_pid=None)
            notify('waiting_gpu',f'标准化诊断的{tag}提取尚未启动，授权GPU0/1/6/7均未通过空闲检查。核验现有进程后接续，保留已完成提取产物。')
            raise SystemExit(0)
        env['CUDA_VISIBLE_DEVICES']=str(gpu)
        with (SUITE/'launch_logs'/f'{tag}_extract.log').open('xb',buffering=0) as stream:
            command=[PYTHON,'-u',str(SUITE/'extract_features.py'),'--experiment',tag,'--workers','4']
            child=subprocess.Popen(command,env=env,cwd=SUITE,stdout=stream,stderr=subprocess.STDOUT)
            update('extracting',experiment=tag,child_pid=child.pid,gpu=gpu)
            code=child.wait();assert code==0,(tag,code)
    update('comparing_scalers',child_pid=None)
    with (SUITE/'launch_logs/comparison.log').open('xb',buffering=0) as stream:
        subprocess.run([SKLEARN,'-u',str(SUITE/'compare_scalers.py')],env=env,cwd=SUITE,stdout=stream,stderr=subprocess.STDOUT,check=True)
    update('complete',child_pid=None)
    notify('completion',f'M01/M04已完成checkpoint的全源训练特征提取及S0/重拟合标准化离线对照完成，GPU{state["gpu"]}可能释放。先核验本批诊断结果.md及CSV，区分几何/语义变化与检测收益；只在诊断支持时设计单项标准化或距离验证。检查已有任务并接续授权空闲GPU，不扩大无依据网格，也不重复已完成提取。')
except Exception as error:
    update('failed',error=repr(error))
    notify('failed',f'标准化诊断失败：{error!r}。检查日志修复实际问题，保留完成产物并恢复独立GPU诊断。')
    raise
