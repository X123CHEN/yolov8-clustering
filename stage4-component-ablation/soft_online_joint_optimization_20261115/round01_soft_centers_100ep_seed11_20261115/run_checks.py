"""Exercise unchanged training and soft-center refresh before the formal batch."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess

suite = Path(__file__).resolve().parent
snapshot = suite/'source_snapshot'
manifest = json.loads((suite/'run_manifest.json').read_text())
python = manifest['python']


def gpu_environment(index):
    gpu = subprocess.check_output(['nvidia-smi',f'--id={index}','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
    if int(gpu[1]) > 100 or int(gpu[2]) > 5:
        raise RuntimeError(f'GPU {index} is occupied: {gpu}')
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=gpu[0],
               OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MPLBACKEND='Agg',
               CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1')
    return env


def worker(index, tasks):
    env = gpu_environment(index)
    for label, source, name, refresh in tasks:
        out = suite/'checks'/label
        out.mkdir()
        command = [python,'-u',str(source/'train_components.py'),'--experiment',name,
                   '--results_path',str(out),'--smoke_steps','2','--smoke_epochs','2']
        if refresh:
            command.append('--smoke_refresh')
        (out/'command.json').write_text(json.dumps(command,indent=2)+'\n')
        with (out/'process.log').open('w') as log:
            result = subprocess.run(command,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT)
        (out/'exit.json').write_text(json.dumps(dict(returncode=result.returncode))+'\n')
        if result.returncode:
            raise RuntimeError(f'{label} failed: {out}/process.log')
        print(f'{label} completed',flush=True)


if __name__ == '__main__':
    old = Path(manifest['source_dependency_reference'])
    jobs = [(4,[('old_hard_training',old,'M04_student25_r100_fixedT',False)]),
            (5,[('new_hard_training',snapshot,'M04_student25_r100_fixedT',False)]),
            (6,[('new_soft_initial',snapshot,'J01_student_r100_soft_centers',False),
                ('new_soft_refresh_r100',snapshot,'J01_student_r100_soft_centers',True)]),
            (7,[('new_soft_refresh_ema_r050',snapshot,'J04_ema_r050_soft_centers',True)])]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker,*job) for job in jobs]
        for future in futures:
            future.result()
    (suite/'checks/smoke_processes_complete.json').write_text('{"complete": true}\n')
