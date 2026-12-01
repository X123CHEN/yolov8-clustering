from pathlib import Path
import runpy
import sys
snapshot = Path(sys.argv.pop(1))
mode = sys.argv.pop(1)
sys.path.insert(0, str(snapshot))
import component_config
config = component_config.EXPERIMENTS['02_latent_multi_unique']
if mode == 'adv_only':
    config['fab'] = False
else:
    config['adversary'] = 'none'
    config['adversarial_weight'] = 0.0
sys.argv = [str(snapshot / 'train_components.py')] + sys.argv[1:]
runpy.run_path(str(snapshot / 'train_components.py'), run_name='__main__')
