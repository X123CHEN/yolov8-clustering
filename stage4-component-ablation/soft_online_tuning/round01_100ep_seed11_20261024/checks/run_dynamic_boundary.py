import sys
import runpy
from pathlib import Path
snapshot = Path(__file__).resolve().parents[1] / 'source_snapshot'
sys.path.insert(0, str(snapshot))
import component_config
component_config.EXPERIMENTS['T04_soft_online_dynamic_tau']['online_warmup_epochs'] = 1
runpy.run_path(str(snapshot / 'train_components.py'), run_name='__main__')
