"""Construct fixed-membership target counterfactuals and run two finite source probes."""
from datetime import datetime
from pathlib import Path
import os,subprocess,time
from common import ROOT,read,write

PYTHON='/data4/czh/anaconda3/envs/yolo_dg/bin/python'


def notify(label,message):
    target=ROOT/'notifications'/f'{label}.json'
    if target.exists() and read(target).get('returncode')==0:return
    text=(f'潜在域中心坐标源验证后台通知。批次目录：{ROOT}。先读项目AGENTS.md、本批实验计划.md及源语义研究自动接续执行约定。'+message+
          ' 用户授权自主接续，仅用启动前确认空闲的0/1/4/5，不抢占。保持100轮seed11、最低源验证检测loss选检测EMA、标准单视图七域；禁止补选未见AP，不扩无依据系数/日程/频次网格，FAB保持。等待期间不轮询模型。')
    cli='/data4/czh/.vscode-server/extensions/openai.chatgpt-26.1007.21434-linux-x64/bin/linux-x86_64/codex'
    r=subprocess.run([cli,'queue','--thread','01a1a5e5-e65f-7770-97c1-ea9bfc15230b','--message',text],capture_output=True,text=True);write(target,dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr,message=text))


def idle_gpu(reserved):
    allowed=read(ROOT.parent/'semantic_conditional_study_20261106/autonomous_execution_policy.json')['allowed_gpus']
    while True:
        query=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True);apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True);processes=subprocess.check_output(['ps','-eo','user,pid,args'],text=True)
        for gpu in [1,4,5,0]:
            assert gpu in allowed
            if gpu in reserved:continue
            row=next(r.split(', ') for r in query.splitlines() if int(r.split(',')[0])==gpu);active=[r for r in apps.splitlines() if r.split(',')[0]==row[1]]
            if not active and int(row[2])<=100 and int(row[3])<=5:
                pids=[r.split(',')[1].strip() for r in apps.splitlines()]
                with (ROOT/'GPU_checks.jsonl').open('a') as f:f.write(__import__('json').dumps(dict(time=datetime.now().isoformat(),gpu=gpu,query=query,applications=apps,active_users=[r for r in processes.splitlines() if len(r.split())>1 and r.split()[1] in pids],reserved_by_this_batch=sorted(reserved)))+'\n')
                return gpu
        time.sleep(60)


def start(label,command,gpu=None):
    env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    if gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(gpu)
    handle=(ROOT/'logs'/f'{label}.log').open('a');p=subprocess.Popen(command,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT)
    write(ROOT/'launches'/f'{label}.json',dict(pid=p.pid,gpu=gpu,command=command));return p


def main():
    assert not (ROOT/'completion.json').exists();write(ROOT/'worker_process.json',dict(pid=os.getpid(),started=datetime.now().isoformat()))
    try:
        write(ROOT/'status.json',dict(phase='target_construction',complete=False))
        p=start('target_construction',[PYTHON,str(ROOT/'construct_targets.py')]);code=p.wait()
        if code:raise RuntimeError('target_construction failed; see logs/target_construction.log')
        assert read(ROOT/'target_construction.json')['complete']
        processes=[];reserved=set()
        for epoch in [26,27]:
            gpu=idle_gpu(reserved);reserved.add(gpu);p=start(f'epoch_{epoch:03d}',[PYTHON,str(ROOT/'paired_gradients.py'),'--epoch',str(epoch)],gpu);processes.append((epoch,p,gpu))
        write(ROOT/'status.json',dict(phase='paired_source_gradients',complete=False,jobs=[dict(epoch=e,pid=p.pid,gpu=g) for e,p,g in processes]))
        failures=[]
        for epoch,p,_ in processes:
            if p.wait():failures.append(epoch)
        if failures:raise RuntimeError(f'source gradient cases failed: {failures}; see per-epoch logs')
        p=start('report',[PYTHON,str(ROOT/'report.py')])
        if p.wait():raise RuntimeError('report.py failed; see logs/report.log')
        write(ROOT/'status.json',dict(phase='complete',complete=True,finished=datetime.now().isoformat(),report=str(ROOT/'诊断结果.md')))
        notify('completion','固定簇成员的中心坐标搬移目标构造、源语义/held-out敏感性和26/27轮同前向train BN梯度均完成。核验诊断结果.md、semantic_summary.csv、paired_association_changes.csv、geometry_and_targets.csv及gradient_summary.csv。round30不支持BN为主因，禁止据此启动BN冻结。搬移保留旧簇关联有结构性偏向，不把country保留或单批余弦当检测收益；仅在源语义与两状态反馈共同支持时登记以C10为对照的单项机制，先查已有任务，不扩搬移形式/系数/频次网格。')
    except Exception as error:
        write(ROOT/'status.json',dict(phase='failed',complete=False,error=str(error)));notify('failed',f'中心坐标源验证中断：{error}。保留已完成目标和源产物，仅修复缺失步骤。');raise


if __name__=='__main__':main()
