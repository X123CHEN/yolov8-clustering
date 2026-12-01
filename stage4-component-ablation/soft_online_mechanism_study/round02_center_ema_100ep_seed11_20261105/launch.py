"""Launch the verified center-smoothing run on a free authorized GPU."""
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime
SUITE=Path(__file__).resolve().parent
NAME='M05_student25_r100_fixedT_center050'
PYTHON='/data4/czh/anaconda3/envs/yolo_dg/bin/python'
assert json.loads((SUITE/'verification.json').read_text())['passed']
state=json.loads((SUITE/'status.json').read_text())
assert state['jobs'][NAME]['phase']=='queued', 'Job already started'
processes=subprocess.check_output(['ps','-eo','user,pid,ppid,args'],text=True)
assert not any(NAME in line and ('workflow worker' in line or 'train_components.py' in line) for line in processes.splitlines()), 'Existing experiment process'
gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True)
(SUITE/'launch_logs/gpu_before_launch.txt').write_text(gpus+'\n'+apps+'\n'+processes)
rows=list(csv.reader(io.StringIO(gpus)))
card=next(row for row in rows if row[0].strip()=='7')
assert int(card[2])<100 and int(card[3])==0, 'GPU7 is occupied'
assert card[1].strip() not in apps, 'GPU7 has compute processes'
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='7',CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
command=[PYTHON,'-u','-m','new_experiments.component_ablation.workflow','worker','--suite',str(SUITE),'--experiment',NAME]
with (SUITE/NAME/'worker.log').open('xb',buffering=0) as stream:
 process=subprocess.Popen(command,cwd=SUITE/'source_snapshot',env=env,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
manifest=dict(pid=process.pid,gpu=7,started_at=datetime.now().astimezone().isoformat(),command=command)
(SUITE/'launch_logs/launch.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest))
