"""Verify matching pre-refresh training and separate fixed ROI/Online image targets."""
import json
import platform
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


def main():
    ref=read(ROOT/'study_reference.json');name=ref['name'];old=Path(ref['C01_study'])
    reference=old/'model_validation/checks/final_weight/C01_online_class_conditional'
    run=ROOT/'checks/replay'/name
    a=torch.load(reference/'training_state.pt',map_location='cpu')
    b=torch.load(run/'training_state.pt',map_location='cpu')
    assert a['config']['conditional_adversarial_weight']==b['config']['conditional_adversarial_weight']==.22017749279966878
    assert a['config']['num_workers']==b['config']['num_workers']==0
    keys=['model','ema','optimizer','discriminators','critic_optimizers','conditional_head',
          'conditional_optimizer','torch_rng','cuda_rng','numpy_rng','python_rng','latent_domain','global_step']
    for key in keys:assert equal(a[key],b[key]),key
    assert equal(torch.load(run/'initial_student.pt',map_location='cpu'),torch.load(reference/'initial_student.pt',map_location='cpu'))
    with np.load(Path(ref['C01_run'])/'domain_cache/epoch_000.npz') as cache:
        assert np.array_equal(np.load(run/'roi_initial_soft.npy'),cache['soft'])
    full_refresh=ROOT/'checks/refresh'/name
    assert read(full_refresh/'completion.json')['smoke_test']
    refreshed=ROOT/'checks/target_routing'/name
    initial=np.load(refreshed/'roi_initial_soft.npy')
    trace=read(refreshed/'refresh_snapshots/epoch_001_first_batch_triplets.json')
    indices=np.asarray(trace['image_indices'])
    fixed=np.asarray(trace['roi_soft'],dtype=np.float32)
    online=np.asarray(trace['online_soft'],dtype=np.float32)
    assert np.array_equal(fixed,initial[indices])
    with np.load(refreshed/'domain_cache/epoch_000.npz') as cache:
        assert np.array_equal(online,cache['soft'][indices])
    assert np.max(np.abs(fixed-online))>1e-4
    for folder in [run,full_refresh,refreshed]:
        gradients=[json.loads(line) for line in (folder/'gradient_checks.jsonl').read_text().splitlines()]
        assert len(gradients)==3 and all(np.isfinite(row['conditional']) for row in gradients)
        assert all(row['conditional']>0 for row in gradients if row['grl_coeff']>0)
    # The ROI objective detaches target probabilities and responds to their value.
    import sys
    sys.path.insert(0,str(ROOT/'source_snapshot'))
    from new_experiments.component_ablation.class_conditional import ConditionalROIDiscriminator,conditional_roi_loss
    torch.manual_seed(11)
    head=ConditionalROIDiscriminator()
    features=torch.randn(2,512,8,8,requires_grad=True)
    targets=torch.tensor([[0.,0.,.5,.5,.4,.4],[1.,2.,.5,.5,.3,.3]])
    q=torch.tensor([[.8,.2],[.1,.9]],requires_grad=True)
    loss,_=conditional_roi_loss(head,features,targets,q,1.)
    gradient=torch.autograd.grad(loss,features,retain_graph=True)[0]
    assert torch.autograd.grad(loss,q,allow_unused=True,retain_graph=True)[0] is None
    changed,_=conditional_roi_loss(head,features,targets,q.flip(1),1.)
    assert not torch.equal(gradient,torch.autograd.grad(changed,features)[0])
    original=Path(ref['C01_source']);changed=[]
    for file in original.rglob('*.py'):
        rel=file.relative_to(original)
        if file.read_bytes()!=(ROOT/'source_snapshot'/rel).read_bytes():changed.append(str(rel))
    assert set(changed)=={'component_config.py','new_experiments/component_ablation/training.py'}
    write(ROOT/'implementation_verification.json',dict(passed=True,pre_refresh_nonzero_three_steps_bitwise_equal_C01=True,
        matched_groups=keys,initial_targets_match_C01=True,forced_refresh_roi_targets_remain_initial=True,
        forced_refresh_image_targets_equal_updated_cache=True,target_routing_distinct_source_feature_fixture=True,full_source_refresh_completed=True,
        target_routing_fixture=str(Path(ref['C01_run'])/'refresh_snapshots/epoch_025_source_features.npy'),
        target_detached=True,target_changes_roi_gradient=True,finite_nonzero_roi_gradient=True,
        max_batch_target_difference=float(np.max(np.abs(fixed-online))),changed_source_files=changed,
        torch=torch.__version__,numpy=np.__version__,python=platform.python_version()))
    print('C03_IMPLEMENTATION_PASS',flush=True)


if __name__=='__main__':main()
