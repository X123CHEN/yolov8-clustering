"""Launch only the remaining C09 postprocessing after checking active jobs."""
from datetime import datetime
import os,subprocess
from common import ROOT,read,write


def main():
    script=ROOT/'resume_postprocessing.py'
    processes=subprocess.check_output(['ps','-eo','user,pid,args'],text=True)
    active=[line for line in processes.splitlines() if any(path in line for path in [str(script),str(ROOT/'worker.py'),str(ROOT/'extract_roi.py'),str(ROOT/'analyze_features.py'),str(ROOT/'verify_report.py')])]
    assert not active,active
    ref=read(ROOT/'study_reference.json');run=ROOT/ref['name']
    assert read(run/'completion.json')['epochs_completed']==100
    assert read(run/'testing/completion.json')['images']==9433
    assert not (ROOT/'final_verification.json').exists()
    env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    command=[ref['python'],'-u',str(script)]
    with (ROOT/'logs/postprocessing_controller.log').open('a') as stream:
        proc=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    write(ROOT/'postprocessing_launch.json',dict(pid=proc.pid,started=datetime.now().isoformat(),command=command,duplicate_jobs=active,GPU_check='worker.idle_gpu checks processes/users/memory/utilization immediately before each GPU stage',allowed_gpus=[0,1,4,5],training_restarted=False,evaluation_repeated=False))
    print('C09_POSTPROCESSING_STARTED',proc.pid,flush=True)


if __name__=='__main__':main()
