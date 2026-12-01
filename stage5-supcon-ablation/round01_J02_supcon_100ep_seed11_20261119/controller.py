"""Run S01 training and evaluation; notify at 50 epochs, completion or errors."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime
from zoneinfo import ZoneInfo

suite=Path(__file__).resolve().parent
snap=suite/'source_snapshot'

def read(p): return json.loads(p.read_text())
def write(p,value):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def stamp(): return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def main():
    lock=(suite/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    m=read(suite/'run_manifest.json');name=m['experiment'];folder=suite/name
    assert read(suite/'verification.json')['passed']
    assert read(suite/'status.json')['phase']=='prepared'
    query=subprocess.check_output(['nvidia-smi',f"--id={m['gpu']}",'--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    uuid,mem,util=map(str.strip,query.strip().split(','))
    assert uuid==m['gpu_uuid'] and int(mem)<100 and int(util)<=5,query
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=uuid,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MPLBACKEND='Agg',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1')
    folder.mkdir(exist_ok=False)
    (suite/'notifications').mkdir(exist_ok=True)
    def notify(label,message):
        p=suite/'notifications'/f'{label}.json'
        if p.exists() and read(p).get('returncode')==0: return True
        try:
            r=subprocess.run([m['cli'],'queue','--thread',m['thread'],'--message',message],capture_output=True,text=True,timeout=60)
            value=dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
        except Exception as e: value=dict(returncode=-1,error=repr(e))
        write(p,value);return value['returncode']==0
    state=dict(experiment=name,controller_pid=os.getpid(),gpu=m['gpu'],gpu_uuid=uuid,started_at=stamp())
    def status(phase,**kwargs):
        state.update(phase=phase,updated_at=stamp(),**kwargs);write(suite/'status.json',state)
    training=[m['python'],'-u',str(snap/'train_components.py'),'--experiment',name,'--results_path',str(suite)]
    testing=[m['python'],'-u','-m','new_experiments.component_ablation.evaluate','--weights',str(folder/'best_epoch_weights.pth'),'--output',str(folder/'testing'),'--experiment',name,'--seed','11']
    write(suite/'launch_manifest.json',dict(controller_pid=os.getpid(),gpu_uuid=uuid,training=training,testing=testing))
    audited50=False;notified50=False
    try:
        for phase,cmd in [('training',training),('testing',testing)]:
            start=time.monotonic()
            with (folder/f'{phase}.log').open('x') as log:
                child=subprocess.Popen(cmd,cwd=snap,env=env,stdout=log,stderr=subprocess.STDOUT)
                status(phase,child_pid=child.pid)
                while True:
                    try: code=child.wait(timeout=300)
                    except subprocess.TimeoutExpired: code=None
                    if phase=='training':
                        p=folder/'epoch_audit.jsonl'
                        epochs=len(p.read_text().splitlines()) if p.exists() else 0
                        status(phase,epochs_completed=epochs)
                        if epochs>=50 and not audited50:
                            from audit_milestone import main as audit
                            audit(50);audited50=True
                        if audited50 and not notified50:
                            notified50=notify('epoch050',f'S01（J02将FAB替换为SupCon）已完成至少50轮。目录：{suite}。50轮自动核验已通过，请读取checks/epoch050_audit.json及记录，简要汇报loss/步数、SupCon与FAB互斥、25/35/45软中心刷新、固定T0及r=0.5；正常则继续原100轮，不询问是否继续，不高频轮询。')
                    if code is not None:
                        if code: raise subprocess.CalledProcessError(code,cmd)
                        break
                    if time.time()-(folder/f'{phase}.log').stat().st_mtime>3600:
                        notify('stalled_'+phase,f'S01 {phase} 日志超过1小时未更新，请核查实际异常。目录：{suite}。')
            state[phase+'_seconds']=time.monotonic()-start
            if phase=='training':
                done=read(folder/'completion.json');assert done['epochs_completed']==100 and not done['smoke_test']
                from audit_milestone import main as audit
                audit(100)
        done=read(folder/'testing/completion.json')
        assert done['images']==9433 and done['domains_completed']==7 and not done['smoke_test']
        actual=read(folder/'testing/evaluation_config.json');base=read(suite/'baseline/evaluation_config.json')
        keys=('confidence_mode','confidence','nms_iou','score_threshold','input_shape','letterbox','tta','classes','coordinates','test_list_sha256','decoder_sha256')
        assert all(actual[k]==base[k] for k in keys)
        assert actual['strict_load'] and actual['smoke_limit']==0
        from report import main as report
        report()
        write(suite/'completion.json',dict(complete=True,epochs=100,domains=7,images=9433,verified=True))
        status('complete',completed_at=stamp())
        notify('complete',f'S01（J02将FAB替换为SupCon，权重0.3、温度0.07）的100轮训练与标准七域9433张单视图评估已完成，自动核验通过。目录：{suite}。请读取测试结果.md、comparison.csv、per_domain_comparison.csv及checks/epoch100_audit.json，向用户汇报相对原J02的逐域/七域/源三域/未见四域差值与机制暴露。保持原J02和TTA记录，不自动追加新训练。')
    except BaseException as e:
        status('failed',error=repr(e))
        notify('failure',f'S01训练/评估出现真实故障：{e!r}。目录：{suite}。请检查日志并修复，保留已完成训练。')
        raise

if __name__=='__main__': main()
