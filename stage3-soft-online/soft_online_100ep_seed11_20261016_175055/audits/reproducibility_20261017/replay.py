"""Replay original and stage-three hard/fixed training on a controlled device."""
import argparse
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path('/data4/czh/yolov8-cluster/yolov8-hard-clustering')
S2 = ROOT/'stage2-k-way/kway_comparison_100ep_seed11_20261015/source_snapshot'
S3 = ROOT/'stage3-soft-online/soft_online_100ep_seed11_20261016_175055/source_snapshot'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--implementation',choices=('original','stage3'),required=True)
    parser.add_argument('--backend',choices=('production','deterministic'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=200)
    args = parser.parse_args()
    if args.backend == 'deterministic':
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    if args.backend == 'deterministic':
        torch.use_deterministic_algorithms(True)
        backend_type = type(torch.backends.cudnn)
        backend_type.benchmark = property(lambda self: False,lambda self,value:None)
        backend_type.deterministic = property(lambda self: True,lambda self,value:None)
    spec=importlib.util.spec_from_file_location('audit_bootstrap',S3/'new_experiments/stage3_soft_online/bootstrap.py')
    bootstrap=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    bootstrap.setup(S2 if args.implementation == 'original' else S3)
    name='new_experiments.kway_domain.training' if args.implementation == 'original' else 'new_experiments.stage3_soft_online.training'
    module=importlib.import_module(name)
    experiment='04_latent_kway_unique' if args.implementation == 'original' else 'A_hard_fixed'
    args.output.mkdir(parents=True,exist_ok=False)
    metadata=dict(implementation=args.implementation,backend=args.backend,steps=args.steps,
                  gpu=os.environ['CUDA_VISIBLE_DEVICES'],training_module=module.__file__,
                  torch=torch.__version__,cuda=torch.version.cuda,python=sys.version,
                  gpu_name=torch.cuda.get_device_name(),torch_threads=torch.get_num_threads())
    sys.argv=[name,'--experiment',experiment,'--results_path',str(args.output),
              '--epochs','100','--seed','11','--batch_size','12','--num_workers','8',
              '--alpha_domain','0.014579329162945357','--smoke_steps',str(args.steps)]
    started=time.perf_counter()
    module.main()
    metadata.update(wall_time_s=time.perf_counter()-started,
                    actual_backend=dict(cudnn_benchmark=torch.backends.cudnn.benchmark,
                                        cudnn_deterministic=torch.backends.cudnn.deterministic,
                                        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                                        cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG')))
    (args.output/'replay.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('REPLAY_COMPLETE',json.dumps(metadata),flush=True)


if __name__ == '__main__':
    main()
