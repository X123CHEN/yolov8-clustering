"""Run same-device paired checks and unmodified-trainer repeatability controls."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT=Path('/data4/czh/yolov8-cluster/yolov8-hard-clustering')
HERE=Path(__file__).resolve().parent
JOBS={
    '0': [('original_det','original','deterministic'),('stage3_det','stage3','deterministic')],
    '1': [('original_prod1','original','production'),('original_prod2','original','production'),
          ('stage3_prod','stage3','production')],
}


def group(gpu,jobs):
    for label,implementation,backend in jobs:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,CUDA_DEVICE_ORDER='PCI_BUS_ID',
                 OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MPLBACKEND='Agg')
        command=[sys.executable,'-u',str(HERE/'replay.py'),'--implementation',implementation,
                 '--backend',backend,'--output',str(HERE/label),'--steps','200']
        print('START',datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),gpu,label,flush=True)
        with (HERE/(label+'.log')).open('w') as stream:
            subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        print('COMPLETE',gpu,label,flush=True)


with ThreadPoolExecutor(max_workers=2) as executor:
    futures=[executor.submit(group,gpu,jobs) for gpu,jobs in JOBS.items()]
    for future in futures:
        future.result()
print('ALL_REPLAYS_COMPLETE',flush=True)
