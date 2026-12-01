"""One screen and GPU per paired experiment, followed by standard seven-domain evaluation."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from utils.comparison_training import ROOT, atomic_json
from new_experiments.stage3_soft_online.latent_domain import EXPERIMENTS
from new_experiments.stage3_soft_online.report import summarize


def stamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',type=Path,required=True)
    parser.add_argument('--experiment',choices=EXPERIMENTS,required=True)
    args = parser.parse_args()
    suite,name = args.suite.resolve(),args.experiment
    folder = suite/name
    folder.mkdir(exist_ok=True)
    lock = (folder/'worker.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config = json.loads((suite/'configs'/f'{name}.json').read_text())
    verification = json.loads((suite/'verification.json').read_text())
    if not verification['passed'] or not verification['A_regression']['passed']:
        raise RuntimeError('Historical regression and all four execution checks must pass')
    entry = suite/'source_snapshot/run_stage3.py'
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(config['gpu']),CUDA_DEVICE_ORDER='PCI_BUS_ID',
               OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MPLBACKEND='Agg')
    timing = json.loads((folder/'timing.json').read_text()) if (folder/'timing.json').exists() else {}

    def update(phase,**extra):
        with (suite/'report.lock').open('a') as shared:
            fcntl.flock(shared,fcntl.LOCK_EX)
            state = json.loads((suite/'status.json').read_text())
            state['jobs'][name].update(phase=phase,gpu=config['gpu'],worker_pid=os.getpid(),
                                      screen=os.environ.get('STY'),updated_at=stamp(),**extra)
            state['complete'] = all(j['phase'] == 'complete' for j in state['jobs'].values())
            atomic_json(suite/'status.json',state)
            summarize(suite)
        print(stamp(),name,phase,extra,flush=True)

    def run(phase,command):
        update(phase,started_at=stamp())
        started = time.perf_counter()
        with (folder/f'{phase}.log').open('ab',buffering=0) as stream:
            stream.write((f'\nSTART {stamp()} {command!r}\n').encode())
            process = subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            atomic_json(folder/'process.json',dict(phase=phase,child_pid=process.pid,
                                                 worker_pid=os.getpid(),gpu=config['gpu']))
            code = process.wait()
        timing[phase+'_s'] = timing.get(phase+'_s',0.)+time.perf_counter()-started
        atomic_json(folder/'timing.json',timing)
        if code:
            raise subprocess.CalledProcessError(code,command)

    try:
        if not (folder/'completion.json').exists():
            command = [sys.executable,'-u',str(entry),'new_experiments.stage3_soft_online.training',
                       '--experiment',name,'--results_path',str(suite),'--epochs','100','--seed','11',
                       '--batch_size','12','--num_workers','8','--alpha_domain',str(config['alpha_domain'])]
            if (folder/'training_state.pt').exists():
                command.append('--resume')
            run('training',command)
        done = json.loads((folder/'completion.json').read_text())
        if done['smoke_test'] or done['epochs_completed'] != 100:
            raise RuntimeError('Formal training did not complete 100 epochs')
        checkpoint = json.loads((folder/'best_checkpoint.json').read_text())
        update('training_complete',selected_epoch=checkpoint['epoch'])
        evaluation = folder/'testing'
        if not (evaluation/'completion.json').exists():
            run('testing',[sys.executable,'-u',str(entry),'new_experiments.kway_domain.evaluation',
                           '--weights',str(folder/'best_epoch_weights.pth'),'--output',str(evaluation),
                           '--experiment',name,'--seed','11'])
        done = json.loads((evaluation/'completion.json').read_text())
        if done['smoke_test'] or done['domains_completed'] != 7 or done['images'] != 9433:
            raise RuntimeError('Standard seven-domain evaluation is incomplete')
        actual = json.loads((evaluation/'evaluation_config.json').read_text())
        project = Path(json.loads((suite/'run_manifest.json').read_text())['project'])
        historical = json.loads((project/'stage2-k-way/kway_comparison_100ep_seed11_20261015/04_latent_kway_unique/testing/evaluation_config.json').read_text())
        for key in ('confidence_mode','confidence','nms_iou','score_threshold','input_shape',
                    'letterbox','tta','classes','coordinates','test_list_sha256','decoder_sha256'):
            if actual[key] != historical[key]:
                raise ValueError('Historical evaluation protocol differs: '+key)
        update('complete',selected_epoch=checkpoint['epoch'])
    except BaseException as error:
        update('failed',error=repr(error))
        raise


if __name__ == '__main__':
    main()
