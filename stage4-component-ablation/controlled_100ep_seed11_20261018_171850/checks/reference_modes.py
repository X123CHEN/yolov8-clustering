from pathlib import Path
import importlib
import sys
from new_experiments.stage3_soft_online.bootstrap import setup
setup(Path(__file__).resolve().parents[1] / 'source_snapshot')
mode = sys.argv.pop(1)
if mode == 'detector':
    import utils.comparison_training as training
    training.EXPERIMENTS['baseline'] = ('latent', True, False)
    training.main()
else:
    module = ('new_experiments.stage3_soft_online.training' if mode == 'soft'
              else 'new_experiments.kway_domain.training')
    importlib.import_module(module).main()
