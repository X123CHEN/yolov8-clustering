"""Shared paths and GPU assignment for the J02 TTA evaluation."""
import json
import os
from pathlib import Path
import subprocess

SUITE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def write(path,value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)


def gpu_environment(index):
    query = subprocess.check_output(['nvidia-smi',f'--id={index}',
        '--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    uuid,memory,utilization = [s.strip() for s in query.strip().split(',')]
    apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                                    '--format=csv,noheader,nounits'],text=True)
    if int(memory)>100 or int(utilization)>5 or uuid in apps:
        raise RuntimeError(f'GPU {index} is occupied: {query.strip()}')
    return dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=uuid,
                OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',
                MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
