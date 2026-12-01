"""Run four isolated GPU workers and notify only at milestones or failures."""
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

def gpu_environment(index):
    query = subprocess.check_output(['nvidia-smi',f'--id={index}',
        '--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    uuid, memory, utilization = [x.strip() for x in query.strip().split(',')]
    if int(memory)>100 or int(utilization)>5:
        raise RuntimeError(f'GPU {index} is occupied: {query.strip()}')
    return dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=uuid,
                OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MPLBACKEND='Agg',
                CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1')

suite = Path(__file__).resolve().parent
snapshot = suite/'source_snapshot'
thread = '01a1df65-9073-75b0-8628-431c554947d1'
cli = '/data4/czh/.vscode-server/extensions/openai.chatgpt-26.1021.22027-linux-x64/bin/linux-x86_64/codex'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def notify(label, message):
    target = suite/'notifications'/f'{label}.json'
    target.parent.mkdir(exist_ok=True)
    if read(target).get('returncode') == 0:
        return
    result = subprocess.run([cli,'queue','--thread',thread,'--message',message],capture_output=True,text=True,timeout=60)
    target.write_text(json.dumps(dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr),ensure_ascii=False,indent=2)+'\n')
    if result.returncode:
        print(f'Notification failed ({label}): {result.stderr}',flush=True)


def main():
    if not read(suite/'verification.json').get('passed'):
        raise RuntimeError('Preflight checks must pass first')
    state = read(suite/'status.json')
    if any(j['phase'] != 'prepared' for j in state['jobs'].values()):
        raise RuntimeError('This batch has already been launched')
    manifest = read(suite/'run_manifest.json')
    environments = {n:gpu_environment(j['gpu']) for n,j in state['jobs'].items()}
    hardware = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu','--format=csv'],text=True)
    (suite/'hardware.csv').write_text(hardware)
    processes = {}
    launches = {}
    for name, job in state['jobs'].items():
        gpu_environment(job['gpu'])
        command = [manifest['python'],'-u','-m','new_experiments.component_ablation.workflow',
                   'worker','--suite',str(suite),'--experiment',name]
        env = environments[name]
        script = '#!/bin/bash\nset -euo pipefail\ncd '+shlex.quote(str(snapshot))+'\n'
        for key in ['CUDA_DEVICE_ORDER','CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','MPLBACKEND','CUBLAS_WORKSPACE_CONFIG','PYTHONDONTWRITEBYTECODE']:
            script += 'export '+key+'='+shlex.quote(env[key])+'\n'
        script += 'exec '+shlex.join(command)+'\n'
        (suite/'launch_logs'/f'{name}.sh').write_text(script)
        with (suite/name/'worker.log').open('x') as log:
            child = subprocess.Popen(command,cwd=snapshot,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        processes[name] = child
        launches[name] = dict(worker_pid=child.pid,gpu=job['gpu'],uuid=env['CUDA_VISIBLE_DEVICES'],command=command)
    (suite/'launch_manifest.json').write_text(json.dumps(dict(controller_pid=os.getpid(),jobs=launches),indent=2)+'\n')
    print('Four workers launched',flush=True)
    while True:
        status = read(suite/'status.json')
        counts = []
        for name, child in processes.items():
            path = suite/name/'metrics/metrics_epoch.csv'
            if path.exists():
                with path.open() as stream:
                    counts.append(len(list(csv.DictReader(stream))))
            else:
                counts.append(0)
            code = child.poll()
            phase = status['jobs'][name]['phase']
            log_path = suite/name/f'{phase}.log'
            if code is None and phase in ('training','testing') and log_path.exists() and time.time()-log_path.stat().st_mtime>3600:
                notify('stalled_'+name, f'联合优化异常：{name} 的{phase}日志已超过一小时未更新，进程尚存。目录：{suite}。请核查实际进程/GPU及日志，确认是否停滞后处理；不自动终止其他作业。')
            if code is not None and (code != 0 or status['jobs'][name]['phase'] != 'complete'):
                notify('failure_'+name, f'联合优化真实故障：{name} worker已退出，返回码{code}。目录：{suite}。请读取该组日志和状态，修复实际问题并按用户授权继续；保留已完成训练。其他组继续运行。')
        if min(counts) >= 50 and not read(suite/'notifications/epoch050.json').get('returncode') == 0:
            with (suite/'checks/epoch050_audit.log').open('w') as log:
                subprocess.run([manifest['python'],str(suite/'audit_milestone.py'),'--epoch','50'],stdout=log,stderr=subprocess.STDOUT)
            notify('epoch050',f'联合优化第五批J17–J20均完成至少50轮。目录：{suite}。请核验loss/优化器步数、25/35/45刷新、软中心目标函数、固定监督T0、拟合温度0.75/1.25T0、r=0.5及2倍权重，写入50轮记录并向用户简要汇报；正常则继续原100轮，不询问是否继续，不高频轮询。')
        if all(p.poll() is not None for p in processes.values()):
            if all(status['jobs'][n]['phase'] == 'complete' for n in processes):
                with (suite/'checks/epoch100_audit.log').open('w') as log:
                    subprocess.run([manifest['python'],str(suite/'audit_milestone.py'),'--epoch','100'],stdout=log,stderr=subprocess.STDOUT)
                notify('epoch100',f'联合优化第五批J17–J20的100轮训练和标准七域评估已全部完成。目录：{suite}。请核验结果与机制暴露，汇总与J02/J04以及T02的对照。用户已授权持续优化到七域VOC AP50≥41.5%，否则依据结果自主设计下一批尽量四组单变量并使用空闲GPU4/5/6/7，不逐次征求确认；仅在达标或有证据表明没有值得继续的方向时收束。')
            break
        time.sleep(60)


if __name__ == '__main__':
    main()
