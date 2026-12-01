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
            notify('epoch050', f'后台50轮检查通知：第十一批两组均已完成至少50轮。批次目录：{suite}。'
                '请仅核验前50轮的实际训练、刷新日程、动态温度、Student聚类特征来源、软目标实际更新幅度及对抗强度，记录诊断后继续等待完成通知；'
                '保持现有完整100轮训练，不按中途日志AP提前换方案，也不启用模型高频轮询。')
            checked50 = True
    time.sleep(300)

notify('completion', f'后台批次完成通知：第十一批T27、T28训练/评估worker均已退出。批次目录：{suite}。'
    '请核验status.json、两组100轮completion.json及七域testing/completion.json，按本会话授权分析结果；'
    '请与T19、T02及T13/T15比较，分析更新率与首次刷新时机的交互并报告。用户2026-11-02最新授权：'
    '若本批正常完成且尚未达到七域VOC AP50原始值>=0.41，结合真实结果和此前讨论直接启动下一批，无需再次确认，仅使用GPU0、1。'
    '候选包括EMA特征配合温和软目标更新，或由本批结果支持的更新率/首次刷新组合，不机械扩展无依据网格。'
    '继续统一入口、完整100轮、源验证loss选权及标准七域评估，记录新批次配置、对照和原因；若达标先汇总，不扩展搜索。'
    '等待期间沿用50轮和完成时一次性通知，不启用模型高频轮询。')
