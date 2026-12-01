from pathlib import Path
import importlib
import sys
snapshot = Path(sys.argv.pop(1))
mode = sys.argv.pop(1)
sys.path.insert(0, str(snapshot))
from new_experiments.stage3_soft_online.bootstrap import setup
setup(snapshot)
module = 'new_experiments.kway_domain.training' if mode == 'country' else 'new_experiments.component_ablation.training'
importlib.import_module(module).main()
