"""Start the four verified experiments in separate GPU-bound screen sessions."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shlex
import subprocess
import sys
from zoneinfo import ZoneInfo

from utils.comparison_training import atomic_json
from new_experiments.stage3_soft_online.latent_domain import EXPERIMENTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',type=Path,required=True)
    args = parser.parse_args()
    suite = args.suite.resolve()
    verified = json.loads((suite/'verification.json').read_text())
    if not verified['passed']:
        raise RuntimeError('All pre-training checks must pass before launch')
    manifest = json.loads((suite/'run_manifest.json').read_text())
    project = Path(manifest['project'])
    entry = suite/'source_snapshot/run_stage3.py'
    launched = {}
    suffix = suite.name.split('seed11_')[1]
    sessions = subprocess.run(['screen','-ls'],capture_output=True,text=True).stdout
    for gpu,name in enumerate(EXPERIMENTS):
        session = f's3_{name[0]}_gpu{gpu}_{suffix}'
        script = suite/'launch_logs'/f'{name}.sh'
        folder = suite/name
        folder.mkdir(exist_ok=True)
        command = [sys.executable,'-u',str(entry),'new_experiments.stage3_soft_online.worker',
                   '--suite',str(suite),'--experiment',name]
        script.write_text('#!/bin/bash\nset -euo pipefail\n'+
            f'cd {shlex.quote(str(project))}\n'+
            f'export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu}\n'+
            'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg\n'+
            f'exec {shlex.join(command)} >> {shlex.quote(str(folder/"worker.log"))} 2>&1\n')
        if session not in sessions:
            subprocess.run(['screen','-dmS',session,'bash',str(script)],check=True)
        launched[name] = dict(gpu=gpu,session=session,script=str(script),command=command)
        print('SCREEN_STARTED',session,flush=True)
    atomic_json(suite/'launch_manifest.json',dict(
        launched_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),jobs=launched))


if __name__ == '__main__':
    main()
