"""Send the next-stage instructions after the round15 workers exit."""
import json
from pathlib import Path
import subprocess
import time

root = Path(__file__).resolve().parent
suite = root.parent / 'soft_online_tuning/round15_temperature_pairs_100ep_seed11_20261104'
thread = '01a16422-7b17-7f12-adcd-bac772234c72'
codex = '/data4/czh/.vscode-server/extensions/openai.chatgpt-26.1007.21434-linux-x64/bin/linux-x86_64/codex'
workers = {name: job['worker_pid'] for name, job in
           json.loads((suite / 'status.json').read_text())['jobs'].items()}
notice = suite / 'completion_notification.json'


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


if notice.exists() and json.loads(notice.read_text()).get('returncode') == 0:
    raise SystemExit('Completion already queued.')

print(f'Waiting for round15 workers: {workers}', flush=True)
while any(alive(pid) for pid in workers.values()):
    time.sleep(300)

message = (root / 'completion_handoff.txt').read_text()
result = subprocess.run([codex, 'queue', '--thread', thread, '--message', message],
                        capture_output=True, text=True)
notice.write_text(json.dumps({
    'worker_pids': workers, 'thread': thread, 'returncode': result.returncode,
    'stdout': result.stdout, 'stderr': result.stderr,
    'handoff': str(root / 'completion_handoff.txt'),
}, ensure_ascii=False, indent=2) + '\n')
print('completion', result.returncode, result.stdout, result.stderr, flush=True)
raise SystemExit(result.returncode)
