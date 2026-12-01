"""Verify head pretraining without Student feedback and exact active-branch replay."""
import json
import sys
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


def boundary_unit():
    sys.path.insert(0,str(ROOT/'source_snapshot'))
    from new_experiments.component_ablation.class_conditional import ConditionalROIDiscriminator,conditional_roi_loss,roi_feature_input
    torch.manual_seed(11);head=ConditionalROIDiscriminator();f=torch.randn(2,512,8,8,requires_grad=True)
    q=torch.tensor([[.8,.2],[.1,.9]],requires_grad=True)
    target=torch.tensor([[0.,0.,.5,.5,.4,.4],[1.,3.,.5,.5,.3,.3]])
    before=roi_feature_input(f,24,25);after=roi_feature_input(f,25,25)
    assert not before.requires_grad and after is f
    early,_=conditional_roi_loss(head,before,target,q,1.)
    assert torch.autograd.grad(early,f,allow_unused=True,retain_graph=True)[0] is None
    assert torch.autograd.grad(early,q,allow_unused=True,retain_graph=True)[0] is None
    head_grad=torch.autograd.grad(early,tuple(head.parameters()),retain_graph=True)
    assert sum(float(g.norm()) for g in head_grad)>0
    late,_=conditional_roi_loss(head,after,target,q,1.)
    assert torch.autograd.grad(late,f,retain_graph=True)[0].norm()>0
    reverse,_=conditional_roi_loss(head,after,target,q,-1.)
    assert torch.equal(torch.autograd.grad(late,f,retain_graph=True)[0],-torch.autograd.grad(reverse,f)[0])
    empty,_=conditional_roi_loss(head,before,target[:0],q,1.)
    assert empty==0 and not empty.requires_grad
    return dict(epoch24_detached=True,epoch25_connected=True,early_head_gradient_positive=True,
        early_student_and_target_gradients_absent=True,late_student_gradient_positive=True,grl_sign=True,empty_roi_zero=True)


def main():
    unit=boundary_unit();ref=read(ROOT/'study_reference.json');old=Path(ref['C01_study'])
    a=torch.load(old/'model_validation/checks/zero/check_conditional_zero/training_state.pt',map_location='cpu')
    pre=ROOT/'checks/pretrain'/ref['name'];p=torch.load(pre/'training_state.pt',map_location='cpu')
    assert a['config']['num_workers']==p['config']['num_workers']==0
    shared=['model','ema','optimizer','discriminators','critic_optimizers','torch_rng','cuda_rng','numpy_rng','python_rng','latent_domain','global_step']
    for key in shared:assert equal(a[key],p[key]),('pretrain',key)
    assert all(int(v['step'])==3 for v in p['conditional_optimizer']['state'].values())
    assert any(not torch.equal(a['conditional_head'][k],p['conditional_head'][k]) for k in p['conditional_head'])
    checks=[json.loads(line) for line in (pre/'gradient_checks.jsonl').read_text().splitlines()]
    assert len(checks)==3 and all(g['conditional']==0 and g['conditional_input_detached'] for g in checks)
    active=ROOT/'checks/active'/ref['active_check'];b=torch.load(active/'training_state.pt',map_location='cpu')
    original=old/'model_validation/checks/final_weight/C01_online_class_conditional'
    c=torch.load(original/'training_state.pt',map_location='cpu')
    groups=shared+['conditional_head','conditional_optimizer']
    for key in groups:assert equal(c[key],b[key]),('active',key)
    checks=[json.loads(line) for line in (active/'gradient_checks.jsonl').read_text().splitlines()]
    assert all(np.isfinite(g['conditional']) and not g['conditional_input_detached'] for g in checks)
    assert all(g['conditional']>0 for g in checks if g['grl_coeff']>0)
    assert equal(torch.load(pre/'initial_student.pt',map_location='cpu'),torch.load(original/'initial_student.pt',map_location='cpu'))
    source=Path(ref['C01_source']);changed=[]
    for file in source.rglob('*.py'):
        rel=file.relative_to(source)
        if file.read_bytes()!=(ROOT/'source_snapshot'/rel).read_bytes():changed.append(str(rel))
    assert set(changed)=={'component_config.py','new_experiments/component_ablation/training.py','new_experiments/component_ablation/class_conditional.py'}
    write(ROOT/'implementation_verification.json',dict(passed=True,boundary_unit=unit,
        pretrain_three_step_student_ema_imagehead_rng_bitwise_equal_C01_zero=True,
        head_learns_during_feature_detach=True,active_three_steps_bitwise_equal_C01_nonzero=True,
        warmup_epochs=25,changed_source_files=changed,torch=torch.__version__,numpy=np.__version__,python=platform.python_version()))
    print('C05_IMPLEMENTATION_PASS',flush=True)


if __name__=='__main__':main()
