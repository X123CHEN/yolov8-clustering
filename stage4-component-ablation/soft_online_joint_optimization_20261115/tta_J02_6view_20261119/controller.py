"""Evaluate the seven fixed test sets in parallel and notify on completion or failure."""
import os
from pathlib import Path
import shlex
import subprocess
import time
from common import SUITE,read,write,gpu_environment
from report import main as report

CLI = '/data4/czh/.vscode-server/extensions/openai.chatgpt-26.1021.22027-linux-x64/bin/linux-x86_64/codex'
THREAD = '01a1df65-9073-75b0-8628-431c554947d1'


def notify(label,message):
    result = subprocess.run([CLI,'queue','--thread',THREAD,'--message',message],capture_output=True,text=True,timeout=60)
    write(SUITE/'launch_logs'/f'notification_{label}.json',dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))


def main():
    manifest = read(SUITE/'run_manifest.json');state = read(SUITE/'status.json')
    assert state['phase']=='prepared' and read(SUITE/'verification.json')['passed']
    processes = {};started = time.monotonic()
    try:
        (SUITE/'hardware.csv').write_text(subprocess.check_output(['nvidia-smi',
            '--query-gpu=index,uuid,name,memory.used,utilization.gpu','--format=csv'],text=True))
        for gpu,selected in manifest['assignments'].items():
            env = gpu_environment(int(gpu));out = SUITE/'shards'/f'gpu{gpu}'
            command = [manifest['python'],'-u','-m','new_experiments.component_ablation.evaluate',
                '--weights',manifest['weights'],'--output',str(out),'--experiment',manifest['experiment'],
                '--seed','11','--domains',*selected]
            shell = '#!/bin/bash\nset -euo pipefail\ncd '+shlex.quote(str(SUITE/'source_snapshot'))+'\n'
            for key in ['CUDA_DEVICE_ORDER','CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','MPLBACKEND','PYTHONDONTWRITEBYTECODE','CUBLAS_WORKSPACE_CONFIG']:
                shell += 'export '+key+'='+shlex.quote(env[key])+'\n'
            (SUITE/'launch_logs'/f'gpu{gpu}.sh').write_text(shell+'exec '+shlex.join(command)+'\n')
            with (SUITE/'launch_logs'/f'gpu{gpu}.log').open('x') as log:
                process = subprocess.Popen(command,cwd=SUITE/'source_snapshot',env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            processes[gpu] = process
            state['jobs'][gpu].update(phase='testing',pid=process.pid,gpu_uuid=env['CUDA_VISIBLE_DEVICES'],command=command)
        state.update(phase='testing',controller_pid=os.getpid());write(SUITE/'status.json',state);report()
        print('Three TTA evaluation processes launched.',flush=True)
        while True:
            for gpu,process in processes.items():
                if state['jobs'][gpu]['phase']=='complete':continue
                code = process.poll()
                if code is not None:
                    if code:raise RuntimeError(f'GPU{gpu} shard failed with code {code}; see launch_logs/gpu{gpu}.log')
                    state['jobs'][gpu].update(phase='complete',returncode=code)
                    write(SUITE/'status.json',state);report()
                    print('SHARD_COMPLETE',gpu,flush=True)
            if all(j['phase']=='complete' for j in state['jobs'].values()):break
            time.sleep(30)
        state.update(phase='complete',elapsed_s=time.monotonic()-started);write(SUITE/'status.json',state);report()
        from verify_final import main as verify
        verified = verify();write(SUITE/'completion.json',dict(complete=True,images=9433,domains=7,tta_views=6,verified=verified['passed']))
        print('J02_TTA_COMPLETE',read(SUITE/'result_summary.json')['comparison'],flush=True)
        notify('completion',f'J02六视图TTA七域9433张测试已完成，最终核验通过。目录：{SUITE}。请读取测试结果.md、comparison.csv和per_domain_comparison.csv，核对与原第30轮同权重无TTA结果的逐域/七域/源三域/未见四域差值并向用户汇报。保持原单视图搜索记录，不追加训练或改变TTA参数。')
    except Exception as error:
        state.update(phase='failed',error=repr(error));write(SUITE/'status.json',state)
        notify('failure',f'J02 TTA评估出现实际故障：{error!r}。目录：{SUITE}。请检查日志、保留完成域并修复后继续七域评估。')
        raise


if __name__=='__main__':
    main()
