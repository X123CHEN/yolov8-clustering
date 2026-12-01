"""Launch the registered finite C10 source audits after checking existing processes."""
from datetime import datetime
import json,os,subprocess
from common import ROOT,read,write


def main():
    processes=subprocess.check_output(['ps','-eo','user,pid,args'],text=True);sibling=ROOT.parent/'round29_assignment_semantic_trajectory_20261110'
    active=[r for r in processes.splitlines() if any(p in r for p in [str(ROOT/'worker.py'),str(ROOT/'extract_roi.py'),str(sibling/'analyze.py')])];assert not active,active
    assert not (ROOT/'completion.json').exists() and not (sibling/'completion.json').exists()
    env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2');command=['/data4/czh/anaconda3/envs/yolo_dg/bin/python','-u',str(ROOT/'worker.py')]
    with (ROOT/'logs/controller.log').open('a') as stream:p=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    write(ROOT/'controller_launch.json',dict(pid=p.pid,command=command,started=datetime.now().isoformat(),duplicate_jobs=active,source_only=True,new_training_jobs=0,GPU_start_check='worker.idle_gpu immediately before feature process'))
    print('MATCHED_SOURCE_AUDITS_STARTED',p.pid,flush=True)


if __name__=='__main__':main()
