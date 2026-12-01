"""Attach to the existing training and use the latest GPU/follow-up policy."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from common import ROOT, read, write
import training_worker as driver

SUITE=driver.SUITE


def notify(label,message):
    path=SUITE/'notifications'/f'{label}.json'
    if path.exists() and read(path).get('returncode')==0:return
    policy=read(ROOT/'autonomous_execution_policy.json')
    text=(f'潜在域研究后台通知。批次目录：{ROOT}。先读项目AGENTS.md、本目录自动接续执行约定.md、'
        f'实验计划.md和decision_report.md。{message}'
        f'用户已授权完成后自主分析并接续有证据支持的下一项验证，无需逐项确认。'
        f'最新授权GPU为{policy["allowed_gpus"]}，每次启动前检查进程/用户/显存，仅用空闲卡，不抢占。'
        '保留旧实验与当前C01的复现能力；每项实验记录假设、对照、单项改动、配置/源码/命令、GPU检查、日志、权重及结果。'
        '保持100轮seed11、源验证检测loss选检测EMA、标准单视图七域；未见域AP不用于训练决策或调参，不按中途AP切换。'
        '依据源训练/源验证诊断选择下一项机制；只并行独立且有依据的任务，不为占卡扩网格；FAB保持原实现。')
    result=subprocess.run([driver.CODEX,'queue','--thread',driver.THREAD,'--message',text],capture_output=True,text=True)
    write(path,dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,thread=driver.THREAD,
        policy=str(ROOT/'自动接续执行约定.md'),message=text))


def idle_gpu():
    while True:
        policy=read(ROOT/'autonomous_execution_policy.json')
        query=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
        ps=subprocess.check_output(['ps','-eo','user,pid,args'],text=True)
        for gpu in policy['gpu_preference']:
            assert gpu in policy['allowed_gpus']
            row=next(line.split(', ') for line in query.splitlines() if int(line.split(',')[0])==gpu)
            active=[line for line in apps.splitlines() if line.split(',')[0]==row[1]]
            pids=[line.split(',')[1].strip() for line in active]
            owners=[line for line in ps.splitlines() if len(line.split())>1 and line.split()[1] in pids]
            if not active and int(row[2])<=100 and int(row[3])<=5:
                with (SUITE/'launch_checks.jsonl').open('a') as f:
                    f.write(json.dumps(dict(time=datetime.now().isoformat(),gpu=gpu,gpu_query=row,applications=active,owners=owners,
                        policy=policy['allowed_gpus']))+'\n')
                return gpu
        print('Authorized cards busy; waiting for a free GPU.',flush=True)
        time.sleep(60)


def alive(pid):
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-pid',type=int,required=True)
    parser.add_argument('--previous-controller-pid',type=int,required=True)
    args=parser.parse_args()
    assert read(SUITE/'training_process.json')['pid']==args.training_pid
    assert alive(args.training_pid)
    driver.idle_gpu=idle_gpu
    driver.notify=notify
    write(SUITE/'continuation_controller_ready.json',dict(pid=os.getpid(),training_pid=args.training_pid,
        previous_controller_pid=args.previous_controller_pid,ready=True,
        policy=str(ROOT/'autonomous_execution_policy.json'),time=datetime.now().isoformat()))
    # Wait for the explicit handoff; leave the GPU process and its workers intact.
    while alive(args.previous_controller_pid):time.sleep(2)
    stop=threading.Event()
    threading.Thread(target=driver.watch_training,args=(stop,),daemon=True).start()
    try:
        while alive(args.training_pid):time.sleep(60)
        done=read(driver.FOLDER/'completion.json')
        assert done['epochs_completed']==100 and not done['smoke_test']
        stop.set()
        driver.run('evaluation',[driver.PYTHON,'-m','new_experiments.component_ablation.evaluate',
            '--weights',str(driver.FOLDER/'best_epoch_weights.pth'),'--output',str(driver.FOLDER/'testing'),
            '--experiment',driver.NAME],gpu=True)
        driver.run('candidate_features',[driver.PYTHON,str(ROOT/'extract_roi.py'),'--experiment','C01'],gpu=True)
        driver.run('candidate_probes',[driver.STATS,str(ROOT/'analyze_features.py'),'--experiment','C01'])
        driver.run('final_verification',[driver.PYTHON,str(ROOT/'verify_final.py')])
        write(SUITE/'status.json',dict(phase='complete',complete=True,finished=datetime.now().isoformat(),
            report=str(ROOT/'final_results.md'),automatic_followup=True,policy=str(ROOT/'自动接续执行约定.md')))
        with (ROOT/'continuation_events.jsonl').open('a') as f:
            f.write(json.dumps(dict(time=datetime.now().isoformat(),event='C01_complete_ready_for_analysis',
                report=str(ROOT/'final_results.md'),next_action='model evidence analysis and next justified experiment'))+'\n')
        notify('completion','C01已完成100轮、标准七域及同协议源ROI探针，最终核验和final_results.md已生成。自动分析完整证据，记录接续决策，准备并启动下一项有独立依据的验证；先查已有任务避免重复。')
    except Exception as error:
        stop.set()
        write(SUITE/'status.json',dict(phase='failed',complete=False,error=str(error),time=datetime.now().isoformat()))
        notify('failed',f'C01接续链中断：{error}。保留现有训练/评估产物，检查日志并修复实际问题，按最新授权自动接续，勿重复已有实验。')
        raise


if __name__=='__main__':main()
