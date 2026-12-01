"""Queue one 50-epoch check and one completion notice for this batch."""
import csv
import json
from pathlib import Path
import subprocess
import time

suite = Path(__file__).resolve().parents[1]
thread = '01a16422-7b17-7f12-adcd-bac772234c72'
codex = '/data4/czh/.vscode-server/extensions/openai.chatgpt-26.1007.21434-linux-x64/bin/linux-x86_64/codex'
jobs = json.loads((suite / 'status.json').read_text())['jobs']
workers = {name: job['worker_pid'] for name, job in jobs.items()}


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def notify(label, message):
    result = subprocess.run([codex, 'queue', '--thread', thread, '--message', message],
                            capture_output=True, text=True)
    (suite / f'{label}_notification.json').write_text(json.dumps({
        'worker_pids': workers, 'thread': thread, 'returncode': result.returncode,
        'stdout': result.stdout, 'stderr': result.stderr,
    }, ensure_ascii=False, indent=2) + '\n')
    print(label, result.returncode, flush=True)


notice50 = suite / 'epoch050_notification.json'
checked50 = notice50.exists() and json.loads(notice50.read_text()).get('returncode') == 0
while any(alive(pid) for pid in workers.values()):
    if not checked50:
        counts = []
        for name in workers:
            path = suite / name / 'metrics/metrics_epoch.csv'
            if path.exists():
                with path.open() as stream:
                    counts.append(len(list(csv.DictReader(stream))))
            else:
                counts.append(0)
        if min(counts) >= 50:
            notify('epoch050', f'后台50轮检查通知：第十四批两组均已完成至少50轮。批次目录：{suite}。'
                '请仅核验前50轮的实际训练、刷新日程、动态温度、Student/EMA聚类特征来源、软目标实际更新幅度及对抗强度，记录诊断后继续等待完成通知；'
                '保持现有完整100轮训练，不按中途日志AP提前换方案，也不启用模型高频轮询。')
            checked50 = True
    time.sleep(300)

notify('completion', f'后台批次完成通知：第十四批T33、T34训练/评估worker均已退出。批次目录：{suite}。'
    '请核验status.json、两组100轮completion.json及七域testing/completion.json，分析真实结果。'
    '与T19/T30比较权重增量，与T07比较同权重Online增量，与T02比较最佳Soft Fixed；T33/T21/T19/T15分析权重与目标更新率交互。'
    '按原始七域VOC AP50>=0.41判断达标，报告源三域、未见四域与选中权重实际经历的刷新。'
    '综合第十三批T31/T32与本批完整结果，按用户授权决定是否继续已有方向或转移至特征、距离、域目标参与对抗机制；不机械扩展网格。'
    '若转移研究重心，新阶段必须存放soft_online_tuning同级soft_online_mechanism_study目录，单独记录对照和原因；仅用GPU0/1/6/7且先检查占用。'
    '若已达标先汇总复现材料，不扩展搜索。等待期间沿用50轮和完成通知，不进行模型高频轮询。')
