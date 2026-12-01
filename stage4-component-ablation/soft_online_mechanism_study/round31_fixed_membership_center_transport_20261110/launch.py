"""Launch the finite center-coordinate source validation without duplicate jobs."""
from datetime import datetime
import os,subprocess
from common import ROOT,write


def main():
    ps=subprocess.check_output(['ps','-eo','user,pid,args'],text=True);active=[r for r in ps.splitlines() if any(p in r for p in [str(ROOT/'worker.py'),str(ROOT/'paired_gradients.py'),str(ROOT/'construct_targets.py')])];assert not active,active
    assert not (ROOT/'completion.json').exists() and not (ROOT/'target_construction.json').exists()
    env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2');cmd=['/data4/czh/anaconda3/envs/yolo_dg/bin/python','-u',str(ROOT/'worker.py')]
    with (ROOT/'logs/controller.log').open('a') as stream:p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    write(ROOT/'controller_launch.json',dict(pid=p.pid,command=cmd,started=datetime.now().isoformat(),duplicate_jobs=active,source_only=True,new_detection_training_jobs=0));print('CENTER_TRANSPORT_SOURCE_STARTED',p.pid,flush=True)


if __name__=='__main__':main()
