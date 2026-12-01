"""Queue milestone and GPU-release follow-ups for the active mechanism batch."""
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
SUITE=ROOT/'round05_center_target050_100ep_seed11_20261105'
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


NAME='M07_student25_r050_fixedT_center050'
print('Watching M07 milestones.',flush=True)
while True:
    job=json.loads((SUITE/'status.json').read_text())['jobs'][NAME]
    if job.get('epochs_completed',0)>=50:
        notify('epoch050','M07中心平滑组已达到50轮。核验中心更新率0.5公式、固定T0、软目标更新率0.5、Student25/10日程；与M01比较刷新熵、JS、标签及中心位移和既有梯度，区分事实与假设，记录后保持100轮原训练。')
    if job['phase']=='complete':
        if notify('completion','M07已完成100轮和七域评估，GPU6可能释放。核验标准协议，以M01为直接对照比较稳定性、七域/源三域/未见四域和所选权重经历的刷新，更新报告。检查是否已有接续任务；仅依据已完成诊断安排独立单机制任务，不扩大参数网格。'):
            break
    elif job['phase']=='failed':
        notify('failed',f'M07执行失败：{job.get("error", "")}。检查日志并修复实际问题，保留有效训练产物，避免重复启动。')
    time.sleep(60)
