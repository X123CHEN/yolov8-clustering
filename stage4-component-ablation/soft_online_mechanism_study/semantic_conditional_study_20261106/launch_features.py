"""Launch independent feature jobs only on currently idle authorized GPUs."""
import os
from pathlib import Path
import subprocess
import sys

from common import ROOT, read, write

PYTHON='/data4/czh/anaconda3/envs/yolo_dg/bin/python'


def main():
    jobs=read(ROOT/'feature_jobs.json') if (ROOT/'feature_jobs.json').exists() else {}
    for gpu in read(ROOT/'autonomous_execution_policy.json')['gpu_preference']:
        # Re-read host state immediately before every launch.
        query=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
        processes=subprocess.check_output(['ps','-eo','user,pid,args'],text=True)
        values=next(line.split(', ') for line in query.splitlines() if int(line.split(',')[0])==gpu)
        relevant=[line for line in apps.splitlines() if line.split(',')[0]==values[1]]
        owners=[]
        for line in relevant:
            pid=line.split(',')[1].strip()
            owners.extend(p for p in processes.splitlines() if len(p.split())>1 and p.split()[1]==pid)
        record=dict(gpu=gpu,gpu_query=values,applications=relevant,owners=owners)
        if relevant or int(values[2])>100 or int(values[3])>5:
            print('BUSY',record,flush=True)
            continue
        selected=None
        for tag in read(ROOT/'study_config.json')['roi_experiments']:
            if (ROOT/'features'/tag/'completion.json').exists(): continue
            if tag in jobs:
                try:
                    os.kill(jobs[tag]['pid'],0)
                    continue
                except ProcessLookupError: pass
            selected=tag;break
        if selected is None: continue
        logs=ROOT/'logs';logs.mkdir(exist_ok=True)
        log=(logs/f'extract_{selected}.log').open('a')
        env=os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(gpu),CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
        command=[PYTHON,'-u',str(ROOT/'extract_roi.py'),'--experiment',selected]
        process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        jobs[selected]=dict(pid=process.pid,gpu=gpu,command=command,prelaunch=record)
        write(ROOT/'feature_jobs.json',jobs)
        print('STARTED',selected,'GPU',gpu,'PID',process.pid,flush=True)


if __name__=='__main__': main()
