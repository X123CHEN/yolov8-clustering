"""Check GPU ownership and launch one explicit job on an authorized idle card."""
import argparse
from pathlib import Path
import os
import subprocess

from common import ROOT, read, write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,choices=read(Path('/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_mechanism_study/semantic_conditional_study_20261106/autonomous_execution_policy.json'))['allowed_gpus'],required=True)
    parser.add_argument('--name',required=True)
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    command=args.command[1:] if args.command[0]=='--' else args.command
    query=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
    processes=subprocess.check_output(['ps','-eo','user,pid,args'],text=True)
    row=next(line.split(', ') for line in query.splitlines() if int(line.split(',')[0])==args.gpu)
    applications=[line for line in apps.splitlines() if line.split(',')[0]==row[1]]
    pids=[line.split(',')[1].strip() for line in applications]
    owners=[line for line in processes.splitlines() if len(line.split())>1 and line.split()[1] in pids]
    if applications or int(row[2])>100 or int(row[3])>5:
        raise RuntimeError(f'GPU{args.gpu} busy: {row}, {applications}, {owners}')
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(args.gpu),CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    log=ROOT/'logs'/f'{args.name}.log';log.parent.mkdir(exist_ok=True)
    handle=log.open('a')
    process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
    write(ROOT/'launches'/f'{args.name}.json',dict(gpu=args.gpu,pid=process.pid,command=command,log=str(log),
        prelaunch=dict(gpu=row,applications=applications,owners=owners)))
    print(args.name,'GPU',args.gpu,'PID',process.pid)


if __name__=='__main__':main()
