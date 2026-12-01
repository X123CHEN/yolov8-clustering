"""Verify the constant-input ablation and its preserved training initialization."""
import csv
import json
import platform
import sys

import numpy as np
import torch

from common import ROOT, read, write


def equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def unit():
    sys.path.insert(0,str(ROOT/'source_snapshot'))
    from new_experiments.component_ablation.class_conditional import ConditionalROIDiscriminator,conditional_roi_loss
    from reference_head import ConditionalROIDiscriminator as OriginalHead
    from utils.comparison_training import pooled_objects
    torch.manual_seed(11);old=OriginalHead()
    old_rng=torch.get_rng_state().clone()
    torch.manual_seed(11);head=ConditionalROIDiscriminator()
    assert torch.equal(old_rng,torch.get_rng_state()),'readout copies must not consume RNG'
    assert torch.equal(head.net[0].weight,old.net[0].weight)
    for readout in head.readouts:
        assert torch.equal(readout.weight,old.net[2].weight) and torch.equal(readout.bias,old.net[2].bias)
    f=torch.randn(2,512,8,8,requires_grad=True)
    targets=torch.tensor([[0.,0.,.25,.25,.3,.3],[0.,1.,.7,.7,.2,.2],[1.,3.,.5,.5,.4,.4]])
    q=torch.tensor([[.7,.3],[.2,.8]],requires_grad=True)
    a,_=conditional_roi_loss(head,f,targets,q,1.)
    ga=torch.autograd.grad(a,f,retain_graph=True)[0]
    baseline,_=conditional_roi_loss(old,f,targets,q,1.)
    gb=torch.autograd.grad(baseline,f,retain_graph=True)[0]
    assert torch.equal(a,baseline) and torch.equal(ga,gb),'initial loss and feature gradient'
    assert torch.autograd.grad(a,q,allow_unused=True,retain_graph=True)[0] is None
    reverse,_=conditional_roi_loss(head,f,targets,q,-1.)
    assert torch.equal(ga,-torch.autograd.grad(reverse,f,retain_graph=True)[0])
    embedding=pooled_objects(f,targets)
    logits=head(embedding,targets[:,1].long(),0.)
    assert torch.equal(logits,old(embedding,targets[:,1].long(),0.))
    ce=-(q.detach()[targets[:,0].long()]*logits.log_softmax(1)).sum(1)
    assert torch.allclose(a,((ce[0]+ce[1])/2+ce[2])/2,atol=1e-7)
    empty,_=conditional_roi_loss(head,f,targets[:0],q,1.)
    assert empty==0 and not torch.autograd.grad(empty,f)[0].any()
    assert sum(p.numel() for p in head.parameters())==67208
    optimizer=torch.optim.Adam(head.parameters(),lr=1e-3)
    x=torch.randn(8,512);classes=torch.zeros(8,dtype=torch.long)
    loss=head(x,classes,0.).log_softmax(1)[:,0].neg().mean()
    optimizer.zero_grad();loss.backward();optimizer.step()
    assert not torch.equal(head(x,classes,0.),head(x,classes+1,0.)),'GT output selection must affect adapted outputs'
    write(ROOT/'objective_verification.json',dict(passed=True,initial_logits_loss_and_feature_gradient_equal_to_C02=True,
        initialization_rng_equal=True,class_selected_outputs_used=True,target_detached=True,grl_sign=True,
        per_image_reduction=True,empty_roi_zero=True,head_parameters=67208,control_parameters=66434))


def main():
    unit()
    reference=read(ROOT/'study_reference.json');old=__import__('pathlib').Path(reference['direct_control_root'])
    old_zero=torch.load(old/'checks/zero_reference0/check_conditional_zero/training_state.pt',map_location='cpu')
    zero=torch.load(ROOT/'checks/zero_reference0/check_C06_conditional_zero/training_state.pt',map_location='cpu')
    assert old_zero['config']['num_workers']==zero['config']['num_workers']==0
    for group in ['model','ema','optimizer','discriminators','critic_optimizers','torch_rng','cuda_rng','numpy_rng','python_rng','latent_domain','global_step']:
        assert equal(old_zero[group],zero[group]),group
    run=ROOT/'checks/positive'/reference['name']
    positive=torch.load(run/'training_state.pt',map_location='cpu')
    initial_reference=old/'checks/positive/C02_online_unconditional_roi/initial_student.pt'
    assert equal(torch.load(run/'initial_student.pt',map_location='cpu'),torch.load(initial_reference,map_location='cpu'))
    with np.load(run/'domain_cache/epoch_000.npz') as a,np.load(__import__('pathlib').Path(reference['direct_control_run'])/'domain_cache/epoch_000.npz') as b:
        for key in ['centers','hard','soft','distances']:assert np.array_equal(a[key],b[key]),key
    assert torch.equal(positive['conditional_head']['net.0.weight'][:,512:],old_zero['conditional_head']['net.0.weight'][:,512:])
    gradients=[json.loads(line) for line in (run/'gradient_checks.jsonl').read_text().splitlines()]
    assert len(gradients)==3 and all(np.isfinite(row['conditional']) for row in gradients)
    assert gradients[0]['grl_coeff']==0 and gradients[0]['conditional']==0
    assert all(row['conditional']>0 for row in gradients if row['grl_coeff']>0)
    assert all(int(value['step'])==3 for value in positive['conditional_optimizer']['state'].values())
    assert not torch.equal(positive['conditional_head']['readouts.0.weight'],positive['conditional_head']['readouts.1.weight'])
    assert len(list(csv.DictReader((run/'metrics/metrics_epoch.csv').open())))==1
    old_source=__import__('pathlib').Path(reference['direct_control_source'])
    allowed={'component_config.py','new_experiments/component_ablation/training.py',
             'new_experiments/component_ablation/class_conditional.py'}
    changed=[]
    for p in old_source.rglob('*.py'):
        rel=str(p.relative_to(old_source))
        if p.read_bytes()!=(ROOT/'source_snapshot'/rel).read_bytes():changed.append(rel)
    assert set(changed)==allowed,changed
    write(ROOT/'implementation_verification.json',dict(passed=True,zero_weight_three_steps_bitwise_equal_to_C02=True,
        initial_student_matches_C02_verified_startup=True,initial_student_reference=str(initial_reference),
        initial_targets_match_C02_formal_run=True,nonzero_finite_roi_gradient=True,
        constant_input_columns_unchanged=True,changed_source_files=changed,
        torch=torch.__version__,numpy=np.__version__,python=platform.python_version()))
    print('C06_IMPLEMENTATION_PASS',flush=True)


if __name__=='__main__':main()
