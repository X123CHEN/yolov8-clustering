"""Verify detached ROI-head pre-updates and unchanged zero-weight training."""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

from common import ROOT,read,write


def equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def detached_unit():
    sys.path.insert(0,str(ROOT/'source_snapshot'))
    from new_experiments.component_ablation.class_conditional import ConditionalROIDiscriminator,conditional_roi_loss
    torch.manual_seed(11);head=ConditionalROIDiscriminator()
    feature=torch.randn(2,512,8,8,requires_grad=True);q=torch.tensor([[.8,.2],[.1,.9]],requires_grad=True)
    target=torch.tensor([[0.,0.,.5,.5,.3,.3],[1.,3.,.5,.5,.4,.4]])
    saved={k:v.clone() for k,v in head.state_dict().items()};saved_feature=feature.detach().clone()
    optimizer=torch.optim.Adam(head.parameters(),lr=1e-5,betas=(.9,.999))
    loss,_=conditional_roi_loss(head,feature.detach(),target,q,0.)
    (.22017749279966878*loss).backward();optimizer.step();optimizer.zero_grad(set_to_none=True)
    assert feature.grad is None and q.grad is None and torch.equal(feature.detach(),saved_feature)
    assert any(not torch.equal(saved[k],v) for k,v in head.state_dict().items())
    assert all(p.grad is None for p in head.parameters())
    return dict(detached_features_unchanged=True,no_student_or_target_gradient=True,head_parameters_changed=True,
                gradients_cleared_before_main_backward=True)


def main():
    unit=detached_unit();ref=read(ROOT/'study_reference.json');old=Path(ref['C01_study'])
    a=torch.load(old/'model_validation/checks/zero/check_conditional_zero/training_state.pt',map_location='cpu')
    zero=ROOT/'checks/zero_reference0'/ref['zero_name']
    b=torch.load(zero/'training_state.pt',map_location='cpu')
    assert a['config']['num_workers']==b['config']['num_workers']==0
    groups=['model','ema','optimizer','discriminators','critic_optimizers','conditional_head','conditional_optimizer',
        'torch_rng','cuda_rng','numpy_rng','python_rng','latent_domain','global_step']
    for group in groups:assert equal(a[group],b[group]),group
    assert json.loads((zero/'epoch_audit.jsonl').read_text().splitlines()[0])['conditional_pre_updates']==0
    positive=ROOT/'checks/positive'/ref['name']
    p=torch.load(positive/'training_state.pt',map_location='cpu')
    initial=old/'model_validation/checks/final_weight/C01_online_class_conditional/initial_student.pt'
    assert equal(torch.load(positive/'initial_student.pt',map_location='cpu'),torch.load(initial,map_location='cpu'))
    assert p['global_step']==3
    assert p['conditional_optimizer']['state']
    assert all(int(v['step'])==6 for v in p['conditional_optimizer']['state'].values())
    assert all(int(v['step'])==3 for v in p['optimizer']['state'].values() if 'step' in v)
    audit=json.loads((positive/'epoch_audit.jsonl').read_text().splitlines()[0])
    assert audit['conditional_pre_updates']==3 and np.isfinite(audit['conditional_pre_loss'])
    gradient=[json.loads(line) for line in (positive/'gradient_checks.jsonl').read_text().splitlines()]
    assert len(gradient)==3 and gradient[0]['grl_coeff']==gradient[0]['conditional']==0
    assert all(np.isfinite(r['conditional']) for r in gradient)
    assert all(r['conditional']>0 for r in gradient if r['grl_coeff']>0)
    with np.load(positive/'domain_cache/epoch_000.npz') as new,np.load(Path(ref['C01_run'])/'domain_cache/epoch_000.npz') as old_cache:
        for key in ['centers','hard','soft','distances']:assert np.array_equal(new[key],old_cache[key])
    original=Path(ref['C01_source']);changed=[]
    for file in original.rglob('*.py'):
        rel=file.relative_to(original)
        if file.read_bytes()!=(ROOT/'source_snapshot'/rel).read_bytes():changed.append(str(rel))
    assert set(changed)=={'component_config.py','new_experiments/component_ablation/training.py'}
    write(ROOT/'implementation_verification.json',dict(passed=True,detached_pre_step=unit,
        zero_weight_three_steps_bitwise_equal_C01=True,matched_groups=groups,initial_student_matches_C01=True,
        initial_targets_match_C01=True,student_updates=3,conditional_head_updates=6,extra_head_steps=3,
        finite_nonzero_roi_gradients=True,changed_source_files=changed,
        torch=torch.__version__,numpy=np.__version__,python=platform.python_version()))
    print('C04_IMPLEMENTATION_PASS',flush=True)


if __name__=='__main__':main()
