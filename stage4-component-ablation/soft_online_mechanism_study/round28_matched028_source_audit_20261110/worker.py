"""Run independent cached-target analysis and one matched-epoch source extraction."""
from datetime import datetime
import json,os,subprocess,time
from pathlib import Path
from common import ROOT,read,write

PYTHON='/data4/czh/anaconda3/envs/yolo_dg/bin/python'
STATS=str(ROOT.parent.parents[1]/'stage0-latent_domain_analysis/.venv/bin/python')
CFG=read(ROOT/'diagnosis_config.json')


def notify(label,message):
    target=ROOT/'notifications'/f'{label}.json'
    if target.exists() and read(target).get('returncode')==0:return
    cli='/data4/czh/.vscode-server/extensions/openai.chatgpt-26.1007.21434-linux-x64/bin/linux-x86_64/codex'
    text=(f'潜在域同轮次源审计后台通知。批次目录：{ROOT}。先读项目AGENTS.md、本批实验计划.md及源语义研究自动接续执行约定。'+message+
        ' 用户授权自主接续，仅用启动前确认空闲的0/1/4/5，不抢占。保持100轮seed11、最低源验证检测loss选检测EMA、标准单视图七域；不补选未见AP、不扩无依据网格，FAB保持。等待期间不轮询模型。')
    result=subprocess.run([cli,'queue','--thread','01a1a5e5-e65f-7770-97c1-ea9bfc15230b','--message',text],capture_output=True,text=True)
    write(target,dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,message=text))


def idle_gpu():
    policy=read(ROOT.parent/'semantic_conditional_study_20261106/autonomous_execution_policy.json')
    while True:
        query=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
        processes=subprocess.check_output(['ps','-eo','user,pid,args'],text=True)
        for gpu in [1,4,5,0]:
            assert gpu in policy['allowed_gpus']
            row=next(r.split(', ') for r in query.splitlines() if int(r.split(',')[0])==gpu);active=[r for r in apps.splitlines() if r.split(',')[0]==row[1]];pids=[r.split(',')[1].strip() for r in active];owners=[r for r in processes.splitlines() if len(r.split())>1 and r.split()[1] in pids]
            if not active and int(row[2])<=100 and int(row[3])<=5:
                with (ROOT/'GPU_checks.jsonl').open('a') as f:f.write(json.dumps(dict(time=datetime.now().isoformat(),gpu=gpu,gpu_query=query,applications=apps,owners=owners,all_active_process_owners=[r for r in processes.splitlines() if len(r.split())>1 and r.split()[1] in [a.split(',')[1].strip() for a in apps.splitlines()]]))+'\n')
                return gpu
        time.sleep(60)


def run(label,command,gpu=False):
    env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    chosen=idle_gpu() if gpu else None
    if gpu:env['CUDA_VISIBLE_DEVICES']=str(chosen)
    write(ROOT/'status.json',dict(phase=label,complete=False,gpu=chosen,command=command,started=datetime.now().isoformat()))
    with (ROOT/'logs'/f'{label}.log').open('a') as f:
        p=subprocess.Popen(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        write(ROOT/'launches'/f'{label}.json',dict(pid=p.pid,gpu=chosen,command=command));code=p.wait()
    if code:raise RuntimeError(f'{label} exited {code}; see logs/{label}.log')


def main():
    sibling=ROOT.parent/'round29_assignment_semantic_trajectory_20261110'
    assert not (ROOT/'completion.json').exists();assert not (sibling/'completion.json').exists()
    env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    stream=(sibling/'logs/analysis.log').open('a');cmd=[STATS,'-u',str(sibling/'analyze.py')];parallel=subprocess.Popen(cmd,cwd=sibling,env=env,stdout=stream,stderr=subprocess.STDOUT)
    write(sibling/'execution_record.json',dict(pid=parallel.pid,command=cmd,started=datetime.now().isoformat(),new_GPU_jobs=0,source_only=True))
    try:
        run('verify_exposure',[PYTHON,str(ROOT/'verify_exposure.py')])
        run('source_features',[PYTHON,str(ROOT/'extract_roi.py'),'--experiment',CFG['new_case']],gpu=True)
        run('source_probes',[STATS,str(ROOT/'analyze_features.py'),'--experiment',CFG['new_case']])
        run('paired_source_comparison',[PYTHON,str(ROOT/'compare_probes.py')])
        code=parallel.wait()
        if code:raise RuntimeError('round29 cached semantic analysis failed; see its logs/analysis.log')
        assert read(sibling/'completion.json')['complete']
        write(ROOT/'status.json',dict(phase='complete',complete=True,finished=datetime.now().isoformat(),report=str(ROOT/'诊断结果.md')))
        notify('completion','C08/C10同28轮检测EMA源探针对照及round29固定中心赋值语义轨迹均已完成。核验两批诊断结果.md、paired_source_probes.csv、semantic_trajectory.csv和early_paired_associations.csv。C10正式选26轮未经历新增赋值，同28轮只是源机制审计，禁止改选或补测未见AP；结合源验证轨迹选择有依据的下一项机制，先查已有任务，证据不足不强行扩日程或目标频次。')
    except Exception as error:
        write(ROOT/'status.json',dict(phase='failed',complete=False,error=str(error)));notify('failed',f'同轮次源审计中断：{error}。保留已完成源产物及全部正式训练，不重复已完成提取。');raise


if __name__=='__main__':main()
