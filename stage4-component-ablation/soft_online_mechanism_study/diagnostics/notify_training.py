"""Queue milestone and GPU-release follow-ups for the active mechanism batch."""
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
SUITE=ROOT/'round01_fixed_temperature_100ep_seed11_20261104'
THREAD='01a1a5e5-e65f-7770-97c1-ea9bfc15230b'
CODEX='/data4/czh/.vscode-server/extensions/openai.chatgpt-26.1007.21434-linux-x64/bin/linux-x86_64/codex'
OUT=SUITE/'notifications'
OUT.mkdir(exist_ok=True)


def notify(label,message):
    path=OUT/f'{label}.json'
    if path.exists() and json.loads(path.read_text()).get('returncode')==0:
        return True
    prefix=f'机制实验后台通知。批次目录：{SUITE}。先读项目AGENTS.md及机制目录的实验计划.md、diagnosis_report.md。'
    suffix=('用户已授权按既定计划自主持续推进，无需逐项确认，尽量减少GPU0/1/6/7空闲；'
            'FAB暂不验证或修改。每次启动前重新检查进程/用户/显存，仅用授权四卡中空闲卡，不抢占。'
            '全部新结果留在soft_online_mechanism_study。保持100轮seed11、源验证检测loss选检测EMA和标准七域评估；'
            '不按中途AP换方案、不扩大无依据网格。优先依据已完成诊断选择单项机制，区分事实与假设。'
            '一次性事件通知即可，不进行模型高频轮询。')
    result=subprocess.run([CODEX,'queue','--thread',THREAD,'--message',prefix+message+suffix],capture_output=True,text=True)
    path.write_text(json.dumps(dict(thread=THREAD,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr),ensure_ascii=False,indent=2)+'\n')
    print(label,result.returncode,flush=True)
    return result.returncode==0


print('Watching milestones and completed GPU jobs.',flush=True)
while True:
    state=json.loads((SUITE/'status.json').read_text())
    jobs=state['jobs']
    if all(j.get('epochs_completed',0)>=50 for j in jobs.values()):
        notify('epoch050','四组均已达到50轮。仅核验固定实际温度T0、初始目标与直接对照一致、各自日程和Student/EMA来源、目标更新率及对抗权重；分析刷新熵、JS和既有检测/域对抗梯度，记录后保持完整训练。')
    if all(j['phase']=='complete' for j in jobs.values()):
        if notify('completion','四组均已完成训练及评估。核验100轮和七域完成产物，分别与T19/T29/T30/T15及T02比较源三域、未见四域、七域及所选权重经历的刷新。检查温度对实际目标/梯度的作用，按实验计划的否定条件判断假设，更新总览和诊断报告。达标按原始AP>=0.41，达标先汇总复现材料；未达标则依据结果直接安排下一批单机制验证并接续空闲GPU。'):
            break
    for name,job in jobs.items():
        if job['phase']=='complete':
            notify(name+'_complete',f'{name}已完成训练和七域评估，原GPU{job["gpu"]}可能释放。核验本组结果并与其直接对照比较；其他组继续原训练。检查是否已有新任务，避免重复；依据已有诊断和本组可支持的结论，为空闲GPU准备并启动可独立开展的下一项验证，不必等待其他卡完成。需要依赖未完成配对结果的改动暂缓。')
        elif job['phase']=='failed':
            notify(name+'_failed',f'{name}执行失败：{job.get("error","")}。检查日志与进程，修复真实问题并使用既有恢复机制继续，保留有效训练产物，避免GPU空闲。')
    time.sleep(60)
