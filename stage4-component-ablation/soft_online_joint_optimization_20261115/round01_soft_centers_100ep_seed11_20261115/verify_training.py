"""Verify unchanged pre-refresh optimization and actual soft-refresh consumption."""
import json
from pathlib import Path
import numpy as np
import torch

suite = Path(__file__).resolve().parent
checks = suite/'checks'
assert json.loads((checks/'smoke_processes_complete.json').read_text())['complete']
assert json.loads((checks/'numeric_verification.json').read_text())['passed']


def equal(a,b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a,b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


folders=[checks/'old_hard_training/M04_student25_r100_fixedT',
         checks/'new_hard_training/M04_student25_r100_fixedT',
         checks/'new_soft_initial/J01_student_r100_soft_centers']
states=[torch.load(f/'training_state.pt',map_location='cpu') for f in folders]
keys=['model','ema','ema_updates','optimizer','discriminators','critic_optimizers','global_step','best_val_loss']
for candidate in states[1:]:
    for k in keys:
        assert equal(states[0][k],candidate[k]), k
initial=np.load(folders[0]/'domain_cache/epoch_000.npz')
refresh_results=[]
for label,name,rate in [('new_soft_refresh_r100','J01_student_r100_soft_centers',1.),
                       ('new_soft_refresh_ema_r050','J04_ema_r050_soft_centers',.5)]:
    folder=checks/label/name
    done=json.loads((folder/'completion.json').read_text())
    assert done['smoke_test'] and done['epochs_completed']==2
    state=torch.load(folder/'training_state.pt',map_location='cpu')
    assert state['global_step']==4
    assert state['config']['online_center_fit']=='soft'
    data=np.load(folder/'domain_cache/epoch_000.npz')
    logits=-data['distances']/float(data['temperature']); logits-=logits.max(1,keepdims=True)
    fresh=np.exp(logits);fresh/=fresh.sum(1,keepdims=True);fresh=fresh.astype(np.float32)
    expected=((1-rate)*initial['soft']+rate*fresh).astype(np.float32)
    assert np.allclose(data['soft'],expected,atol=2e-7)
    assert np.allclose(data['soft'].sum(1),1.,atol=2e-7)
    assert not np.array_equal(data['soft'],initial['soft'])
    assert not equal(state['model'],states[0]['model'])
    assert all(torch.isfinite(t).all() for t in state['model'].values() if torch.is_floating_point(t))
    fit=json.loads((folder/'domain_cache/soft_fit_000.json').read_text())
    assert fit['converged'] and fit['center_distance']>1e-3
    assert min(fit['soft_mass'])>1
    assert np.max(np.diff(fit['objective']))<=1e-6
    assert float(data['temperature'])==float(initial['temperature'])
    refresh_results.append(dict(experiment=name,rate=rate,optimizer_steps=state['global_step'],
                                objective_start=fit['objective'][0],objective_end=fit['objective'][-1],
                                soft_fit_iterations=fit['iterations'],center_distance=fit['center_distance']))
result=dict(passed=True,pre_refresh_exact_keys=keys,pre_refresh_optimizer_steps=states[0]['global_step'],
            actual_soft_refresh=refresh_results,numeric_report='checks/numeric_verification.json')
(suite/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False))
