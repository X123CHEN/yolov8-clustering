"""Single training entry for the presets in component_config.py."""
import os
from pathlib import Path
import argparse

from component_config import DEFAULT_EXPERIMENT, resolve

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--experiment', default=DEFAULT_EXPERIMENT)
selected, _ = parser.parse_known_args()
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', str(resolve(selected.experiment)['gpu']))

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

from new_experiments.component_ablation.bootstrap import setup


if __name__ == '__main__':
    setup(Path(__file__).resolve().parent)
    from new_experiments.component_ablation.training import main
    main()
