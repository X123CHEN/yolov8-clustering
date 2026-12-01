"""Fresh GPU checks, finite subprocess jobs and milestone notifications."""
from datetime import datetime
import json
import os
import subprocess
import threading
import time
from common import ROOT, ALLOWED_GPUS, read, write

LOCK = threading.Lock()
RESERVED = set()


def notify(label, message):
    path = ROOT/'notifications'/f'{label}.json'
    if path.exists() and read(path).get('returncode') == 0:
        return
    cli = '/data4/czh/.vscode-server/extensions/openai.chatgpt-26.1007.21434-linux-x64/bin/linux-x86_64/codex'
    text = (f'Online有效暴露验证后台通知。批次目录：{ROOT}。先读项目AGENTS.md和本批实验计划.md、status.json。'
            +message+' 用户已授权自动接续，100轮seed11，每轮完整训练状态保留；A为全程最低源验证loss，B为三次有效中心更新后再完成10轮的最低源验证loss，Fixed使用时间匹配窗口。仅启动前确认空闲的0/1/4/5，不抢占；FAB保持，未见AP不选权/调参，不删除权重。等待期间不轮询模型。')
    result = subprocess.run([cli,'queue','--thread','01a1a5e5-e65f-7770-97c1-ea9bfc15230b','--message',text],capture_output=True,text=True)
    write(path,dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,message=text))


def acquire(label, preferred_gpu=None):
    while True:
        with LOCK:
            query = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
            ps = subprocess.check_output(['ps','-eo','user,pid,args'],text=True)
            pids = [r.split(',')[1].strip() for r in apps.splitlines()]
            owners = [r for r in ps.splitlines() if len(r.split())>1 and r.split()[1] in pids]
            for gpu in ([preferred_gpu] if preferred_gpu is not None else ALLOWED_GPUS):
                assert gpu in ALLOWED_GPUS
                row = next(r.split(', ') for r in query.splitlines() if int(r.split(',')[0])==gpu)
                active = [r for r in apps.splitlines() if r.split(',')[0]==row[1]]
                if gpu not in RESERVED and not active and int(row[2])<=100 and int(row[3])<=5:
                    RESERVED.add(gpu)
                    with (ROOT/'gpu_checks.jsonl').open('a') as f:
                        f.write(json.dumps(dict(time=datetime.now().isoformat(),job=label,gpu=gpu,query=query,apps=apps,owners=owners))+'\n')
                    return gpu
        time.sleep(60)


def run_gpu(label, command, cwd=None, monitor=None, preferred_gpu=None):
    gpu = acquire(label, preferred_gpu)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu),CUDA_DEVICE_ORDER='PCI_BUS_ID',
               OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    try:
        with (ROOT/'logs'/f'{label}.log').open('a') as log:
            process = subprocess.Popen(command,cwd=cwd or ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            write(ROOT/'launches'/f'{label}.json',dict(pid=process.pid,gpu=gpu,command=command,cwd=str(cwd or ROOT),started=datetime.now().isoformat()))
            if monitor:
                threading.Thread(target=monitor,args=(process,),daemon=True).start()
            code = process.wait()
        if code:
            raise RuntimeError(f'{label} exited {code}; see logs/{label}.log')
        return gpu
    finally:
        with LOCK:
            RESERVED.remove(gpu)
