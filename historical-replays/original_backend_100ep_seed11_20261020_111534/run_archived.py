"""Execute archived entry points with relocated data paths and runtime records."""
import importlib
import json
import os
from pathlib import Path
import platform
import runpy
import sys


def normalize(value):
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize(v) for v in value]
    if isinstance(value, str):
        return value.replace('/latent_domain_analysis/', '/stage0-latent_domain_analysis/')
    return value


def main():
    job, phase = Path(sys.argv[1]).resolve(), sys.argv[2]
    arguments = sys.argv[3:]
    manifest = json.loads((job / 'manifest.json').read_text())
    snapshot = Path(manifest['source_snapshot' if phase == 'training' else 'evaluation_snapshot'])
    project = Path(manifest['project'])
    sys.path.insert(0, str(snapshot))

    class DataRoot(type(project)):
        def __truediv__(self, key):
            aliases = {
                'latent_domain_analysis/domain_splits': project / 'stage0-latent_domain_analysis/domain_splits',
                'latent_domain_analysis/results/final_cluster_labels.csv': project / 'stage0-latent_domain_analysis/results/final_cluster_labels.csv',
            }
            if phase == 'testing' and manifest['job'] == 's1_latent_unique':
                aliases['utils/utils_bbox.py'] = snapshot / 'utils/utils_bbox.py'
            return aliases.get(str(key), project / key)

    import utils.comparison_training as training
    if manifest['job'] == 's3_soft_fixed':
        from new_experiments.stage3_soft_online.bootstrap import setup
        setup(snapshot)
    else:
        training.ROOT = DataRoot(project)
        training.EXPERT_ROOT = project.parent / 'yolov8-pretrain/results/expert_pretrain_20261004_200ep'
        import utils.comparison_evaluation as evaluation
        evaluation.ROOT = DataRoot(project)

    if phase == 'training':
        original_save = training.atomic_json

        def record_config(path, value):
            original_save(path, value)
            if Path(path).name != 'run_config.json':
                return
            import torch
            actual = dict(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
            reference = json.loads((Path(manifest['reference_run']) / 'run_config.json').read_text())
            old, new = normalize(reference), normalize(value)
            differences = {key: [old.get(key), new.get(key)] for key in old.keys() | new.keys()
                           if old.get(key) != new.get(key)}
            modules = {name: str(Path(module.__file__).resolve()) for name, module in list(sys.modules.items())
                       if name.startswith(('utils.', 'nets.', 'new_experiments.')) and getattr(module, '__file__', None)}
            record = dict(backend=actual, backend_matches_requested=actual == manifest['backend'],
                config_differences_after_path_relocation=differences,
                environment=dict(python=platform.python_version(), torch=torch.__version__,
                    torchvision=getattr(sys.modules.get('torchvision'), '__version__', None),
                    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version()),
                executable=sys.executable, gpu_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
                loaded_modules=modules, restoration_limitations=manifest['restoration_limitations'])
            original_save(job / 'runtime_verification.json', record)
            print('HISTORICAL_BACKEND ' + json.dumps(actual), flush=True)
            if actual != manifest['backend'] or differences:
                raise RuntimeError('Runtime backend/config differs from the requested historical replay; see runtime_verification.json')

        training.atomic_json = record_config
        if manifest['training_file']:
            entry = snapshot / manifest['training_file']
            sys.argv = [str(entry)] + arguments
            runpy.run_path(str(entry), run_name='__main__')
        else:
            module = manifest['training_module']
            sys.argv = [module] + arguments
            if manifest['job'] == 's3_soft_fixed':
                importlib.import_module(module).main()
            else:
                runpy.run_module(module, run_name='__main__')
    elif phase == 'testing':
        if manifest['job'] == 's1_latent_unique':
            entry = snapshot / 'get_map_new.py'
            sys.argv = [str(entry)] + arguments
            runpy.run_path(str(entry), run_name='__main__')
        else:
            module = 'new_experiments.kway_domain.evaluation'
            sys.argv = [module] + arguments
            importlib.import_module(module).main()
    else:
        raise ValueError(phase)


if __name__ == '__main__':
    main()
