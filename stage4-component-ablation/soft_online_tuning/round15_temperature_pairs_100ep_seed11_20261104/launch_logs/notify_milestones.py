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
            notify('epoch050', f'后台50轮检查通知：第十五批T35/T36/T37均已完成至少50轮。批次目录：{suite}。'
                '请仅核验前50轮实际训练、初始温度、T35固定目标无刷新、T36/T37的25/10刷新日程和Student来源、动态温度系数0.375/0.625、软目标更新率0.5及对抗权重0.029158658325890714。'
                '记录诊断后继续完整100轮及自动七域评估，不按中途AP改变方案，不启用模型高频轮询。')
            checked50 = True
    time.sleep(300)

notify('completion', f'后台批次完成通知：第十五批T35/T36/T37训练及评估worker均已退出。批次目录：{suite}。'
    '核验status.json、三组100轮completion.json和七域testing/completion.json。'
    '比较T36/T35、T19/T02、T37/T09三个温度下的Online增量及差上差；T35对T02、T36/T37对T19分析温度变化。初始温度同步改变，勿归因于仅刷新温度。'
    '报告原始七域VOC AP50、源三域、未见四域、选中权重实际经历的刷新，按原始all7>=0.41判定达标。'
    '依据真实结果和最新授权决定下一批，不机械扩展温度网格；如已达标先汇总复现材料，不扩展搜索。若转向特征/距离/域目标机制，结果另存soft_online_tuning同级soft_online_mechanism_study。'
    '仅用GPU0/1/6/7并先检查占用；等待沿用50轮和完成一次性通知，不启用模型高频轮询。')
