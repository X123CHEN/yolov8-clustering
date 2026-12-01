import json
from pathlib import Path
import sys
import torch

snapshot = Path(__file__).resolve().parents[1] / 'source_snapshot'
sys.path.insert(0, str(snapshot))
from new_experiments.component_ablation.bootstrap import setup
setup(snapshot)
from new_experiments.component_ablation import training
from new_experiments.component_ablation.latent_domain import DomainTargetCache

original = DomainTargetCache.refresh
def inspect_refresh(cache, model, completed_epochs, batch_size, workers):
    assert completed_epochs == 1
    folder = cache.folder.parent
    state = torch.load(folder / 'training_state.pt', map_location='cpu')
    assert state['global_step'] == 2 and state['ema_updates'] == 2
    actual = model.state_dict()
    assert set(actual) == set(state['ema'])
    assert all(torch.equal(value.detach().cpu(), state['ema'][key]) for key, value in actual.items())
    differences = sum(not torch.equal(value, state['model'][key]) for key, value in state['ema'].items()
                      if value.is_floating_point())
    assert differences > 0
    assert all(not parameter.requires_grad for parameter in model.parameters())
    (folder / 'ema_feature_source_check.json').write_text(json.dumps(dict(
        completed_epochs=completed_epochs, supplied_model_matches_saved_ema=True,
        matched_tensors=len(actual), floating_tensors_different_from_student=differences,
        global_step=state['global_step'], ema_updates=state['ema_updates'])) + '\n')
    return original(cache, model, completed_epochs, batch_size, workers)
DomainTargetCache.refresh = inspect_refresh
# Verification only: exercise the feature switch after an optimizer/EMA update.
training.refresh_due = lambda completed, warmup, interval, last: completed == 1
training.main()
