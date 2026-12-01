"""Run two independent finite parameter-space source probes."""
from datetime import datetime
from pathlib import Path
import os,subprocess,time
from common import ROOT,read,write

PYTHON='/data4/czh/anaconda3/envs/yolo_dg/bin/python'


def notify(label,message):
    target=ROOT/'notifications'/f'{label}.json'
    if target.exists() and read(target).get('returncode')==0:return
    text=(f'潜在域参数反馈源诊断后台通知。批次目录：{ROOT}。先读项目AGENTS.md、本批实验计划.md及源语义研究自动接续执行约定。'+message+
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
    write(ROOT/'worker_process.json',dict(pid=os.getpid(),started=datetime.now().isoformat()))
    try:
        processes=[];reserved=set()
        for case in ['C08','C10']:
            if (ROOT/case/'completion.json').exists():continue
            gpu=idle_gpu(reserved);reserved.add(gpu)
            p=start(case,[PYTHON,'-u',str(ROOT/'parameter_feedback.py'),'--case',case],gpu)
            processes.append((case,p,gpu))
        write(ROOT/'status.json',dict(phase='parameter_source_feedback',complete=False,jobs=[dict(case=c,pid=p.pid,gpu=g) for c,p,g in processes]))
        failures=[]
        for case,p,_ in processes:
            if p.wait():failures.append(case)
        if failures:raise RuntimeError(f'source parameter feedback failed: {failures}; see logs')
        p=start('report',[PYTHON,str(ROOT/'report.py')])
        if p.wait():raise RuntimeError('report failed; see logs/report.log')
        write(ROOT/'status.json',dict(phase='complete',complete=True,finished=datetime.now().isoformat()))
        notify('completion','C08/C10同28轮完整源验证检测EMA梯度和96张源训练图参数空间/全局裁剪边际诊断完成。核验诊断结果.md、summary.csv、各组parameter_feedback.csv及validation_reference.json。round31中心搬移联合支持条件未满足，训练候选已关闭。当前梯度只是源验证附近一阶方向，不能直接作为检测收益或将验证梯度用于训练；根据跨状态源反馈定位具体机制后再决定接续，不扩权重/中心/频次网格，先查已有任务。')
    except Exception as error:
        write(ROOT/'status.json',dict(phase='failed',complete=False,error=str(error)))
        notify(f'failed_{os.getpid()}',f'参数反馈源诊断中断：{error}。保留完成分组和已有产物，仅修复实际缺失步骤。')
        raise


if __name__=='__main__':main()
