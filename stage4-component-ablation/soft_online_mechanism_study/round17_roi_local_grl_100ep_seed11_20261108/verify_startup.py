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


def coefficient_unit():
    from new_experiments.component_ablation.class_conditional import roi_adversarial_coefficient,ConditionalROIDiscriminator,conditional_roi_loss
    from new_experiments.component_ablation.discriminator import dann_coefficient
    total=100*1062;warm=25*1062
    assert roi_adversarial_coefficient(warm-1,total,warm)==0
    assert roi_adversarial_coefficient(warm,total,warm)==0 and dann_coefficient(warm,total)>.84
    assert roi_adversarial_coefficient(warm+1,total,warm)>0
    assert roi_adversarial_coefficient(total,total,warm)==dann_coefficient(total,total)
    assert all(roi_adversarial_coefficient(step,total,0)==dann_coefficient(step,total) for step in [0,1,warm,total-1,total])
    torch.manual_seed(11);head=ConditionalROIDiscriminator();f=torch.randn(2,512,8,8,requires_grad=True)
    q=torch.tensor([[.8,.2],[.1,.9]],requires_grad=True);target=torch.tensor([[0.,0.,.5,.5,.4,.4],[1.,3.,.5,.5,.3,.3]])
    full,_=conditional_roi_loss(head,f,target,q,1.)
    factor=roi_adversarial_coefficient(warm+1,total,warm)
    local,_=conditional_roi_loss(head,f,target,q,factor)
    assert torch.equal(full,local)
    g_full=torch.autograd.grad(full,f,retain_graph=True)[0];g_local=torch.autograd.grad(local,f,retain_graph=True)[0]
    assert torch.allclose(g_local,g_full*factor,rtol=1e-5,atol=1e-9)
    assert torch.autograd.grad(local,q,allow_unused=True,retain_graph=True)[0] is None
    old_head=torch.autograd.grad(full,tuple(head.parameters()),retain_graph=True)
    new_head=torch.autograd.grad(local,tuple(head.parameters()),retain_graph=True)
    assert all(torch.equal(a,b) for a,b in zip(old_head,new_head))
    initial,_=conditional_roi_loss(head,f,target,q,0.)
    assert not torch.autograd.grad(initial,f)[0].any()
    write(ROOT/'objective_verification.json',dict(passed=True,activation_step_roi_grl_zero=True,image_grl_at_activation=dann_coefficient(warm,total),
        next_step_positive=True,gamma10_unchanged=True,zero_warmup_equals_original_curve=True,
        only_student_gradient_scaled=True,head_gradient_and_loss_unchanged=True,target_detached=True))


def main():
    boundary=boundary_unit();coefficient_unit();ref=read(ROOT/'study_reference.json');old=Path(ref['direct_control_root'])
    groups=['model','ema','optimizer','discriminators','critic_optimizers','torch_rng','cuda_rng','numpy_rng','python_rng','latent_domain','global_step','conditional_head','conditional_optimizer']
    for directory,new_name,old_name in [('pretrain',ref['name'],'C05_online_roi_grl_warm25'),('active',ref['active_check'],'check_C05_roi_grl_active')]:
        control=old/'checks'/directory/old_name;candidate=ROOT/'checks'/directory/new_name
        a=torch.load(control/'training_state.pt',map_location='cpu');b=torch.load(candidate/'training_state.pt',map_location='cpu')
        assert a['config']['num_workers']==b['config']['num_workers']==0
        for key in groups:assert equal(a[key],b[key]),(directory,key)
        assert equal(torch.load(control/'initial_student.pt',map_location='cpu'),torch.load(candidate/'initial_student.pt',map_location='cpu'))
        assert all(int(v['step'])==3 for v in b['conditional_optimizer']['state'].values())
        checks=[json.loads(line) for line in (candidate/'gradient_checks.jsonl').read_text().splitlines()]
        assert len(checks)==3 and all(np.isfinite(g['conditional']) for g in checks)
        if directory=='pretrain':assert all(g['conditional']==0 and g['conditional_input_detached'] and g['conditional_grl_coeff']==0 for g in checks)
        else:assert all(g['conditional_grl_coeff']==g['grl_coeff'] and (g['conditional']>0)==(g['grl_coeff']>0) for g in checks)
    source=Path(ref['direct_control_source']);changed=[]
    for file in source.rglob('*.py'):
        rel=file.relative_to(source)
        if file.read_bytes()!=(ROOT/'source_snapshot'/rel).read_bytes():changed.append(str(rel))
    assert set(changed)=={'component_config.py','new_experiments/component_ablation/training.py','new_experiments/component_ablation/class_conditional.py'}
    write(ROOT/'implementation_verification.json',dict(passed=True,boundary_unit=boundary,
        pretrain_three_steps_all_states_bitwise_equal_C05=True,zero_warmup_three_steps_all_states_bitwise_equal_C05_active=True,
        schedule_verified=True,changed_source_files=changed,torch=torch.__version__,numpy=np.__version__,python=platform.python_version()))
    print('C07_IMPLEMENTATION_PASS',flush=True)


if __name__=='__main__':main()
