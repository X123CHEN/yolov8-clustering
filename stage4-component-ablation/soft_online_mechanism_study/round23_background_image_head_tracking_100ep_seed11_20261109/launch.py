"""Launch the registered C09 pipeline after fresh host GPU and owner checks."""
import os,json,subprocess
from datetime import datetime
from pathlib import Path
root=Path(__file__).resolve().parent
assert not (root/'C09_online_background_image_head_prestep/run_config.json').exists(),'Formal C09 exists; inspect it instead of restarting.'
assert json.loads((root/'objective_verification.json').read_text())['passed']
procs=subprocess.check_output(['ps','-eo','user,pid,args'],text=True)
existing=[r for r in procs.splitlines() if str(root/'worker.py') in r or str(root/'source_snapshot/train_components.py') in r]
assert not existing,existing
query=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
pids=[x.split(',')[1].strip() for x in apps.splitlines()]
(root/'controller_start_check.json').write_text(json.dumps(dict(time=datetime.now().isoformat(),gpu_query=query,compute_apps=apps,owners=[r for r in procs.splitlines() if len(r.split())>1 and r.split()[1] in pids],allowed=[0,1,4,5]),indent=2))
rows=[r.split(', ') for r in query.splitlines()]
idle=[int(r[0]) for r in rows if int(r[0]) in [0,1,4,5] and int(r[2])<=100 and int(r[3])<=5 and not any(a.split(',')[0]==r[1] for a in apps.splitlines())]
assert idle,'No authorized idle GPU; controller not started'
env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
with (root/'logs/controller.log').open('a') as f:
 p=subprocess.Popen(['/data4/czh/anaconda3/envs/yolo_dg/bin/python','-u',str(root/'worker.py')],cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
(root/'controller_launch.json').write_text(json.dumps(dict(pid=p.pid,started=datetime.now().isoformat(),idle=idle,command=['/data4/czh/anaconda3/envs/yolo_dg/bin/python','-u',str(root/'worker.py')]),indent=2))
print(json.dumps(dict(controller_pid=p.pid,idle_authorized=idle)))
