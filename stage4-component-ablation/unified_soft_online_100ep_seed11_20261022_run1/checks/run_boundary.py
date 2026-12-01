from pathlib import Path
import runpy
import sys
snapshot = Path(sys.argv.pop(1))
sys.path.insert(0, str(snapshot))
import component_config
from new_experiments.component_ablation.bootstrap import setup
setup(snapshot)
import random
import numpy as np
import torch
from new_experiments.component_ablation.verify import compare
import new_experiments.component_ablation.latent_domain as latent
extract = latent.extract_style_features
def checked_extract(model, paths, batch_size, workers):
    before = {k: v.detach().cpu().clone() for k, v in model.backbone.state_dict().items()}
    modes = [m.training for m in model.modules()]
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
    features = extract(model, paths, batch_size, workers)
    after = {k: v.detach().cpu() for k, v in model.backbone.state_dict().items()}
    compare(before, after, 'refresh/backbone_and_bn')
    compare(modes, [m.training for m in model.modules()], 'refresh/modes')
    compare(rng, (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()), 'refresh/rng')
    assert features.shape == (12742, 256)
    print('REFRESH_EXTRACTION_STATE_PRESERVED', flush=True)
    return features
latent.extract_style_features = checked_extract
for name in ('C_hard_online', 'D_soft_online'):
    component_config.EXPERIMENTS[name]['online_warmup_epochs'] = 1
sys.argv = [str(snapshot / 'train_components.py')] + sys.argv[1:]
runpy.run_path(str(snapshot / 'train_components.py'), run_name='__main__')
