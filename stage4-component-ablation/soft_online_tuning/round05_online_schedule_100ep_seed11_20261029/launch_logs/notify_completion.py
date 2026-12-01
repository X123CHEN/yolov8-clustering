"""Notify this conversation once the current experiment workers have exited."""
import json
from pathlib import Path
import subprocess
import time

suite = Path(__file__).resolve().parents[1]
workers = (128332, 128333)
thread = '01a16422-7b17-7f12-adcd-bac772234c72'
codex = '/data4/czh/.vscode-server/extensions/openai.chatgpt-26.1007.21434-linux-x64/bin/linux-x86_64/codex'


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


while any(alive(pid) for pid in workers):
    time.sleep(300)

message = (
    '后台批次完成通知：T11、T12的训练/评估worker均已退出。'
    f'请核验{suite}/status.json及两组completion.json、testing/completion.json，'
    '按本会话已授权的持续目标分析真实结果；若未达标且实验正常完成，'
    '仅用GPU2、3安排下一批。用户要求避免模型高频轮询，等待后续批次时沿用一次性完成通知。'
)
result = subprocess.run([codex, 'queue', '--thread', thread, '--message', message],
                        capture_output=True, text=True)
(suite / 'completion_notification.json').write_text(json.dumps({
    'worker_pids': workers, 'thread': thread, 'returncode': result.returncode,
    'stdout': result.stdout, 'stderr': result.stderr,
}, ensure_ascii=False, indent=2) + '\n')
print('COMPLETION_NOTIFICATION_RETURN_CODE', result.returncode, flush=True)
