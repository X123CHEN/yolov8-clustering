"""Verify isolated image-head updates and the inactive/active training paths."""
import gc,platform,sys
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


def unit():
    torch.set_num_threads(2);torch.manual_seed(11);sys.path.insert(0,str(ROOT/'source_snapshot'))
    from new_experiments.component_ablation.discriminator import KWayDiscriminator
    from new_experiments.component_ablation.image_head_tracking import detached_image_head_step
    head=KWayDiscriminator(2,input_channels=512).train();opt=torch.optim.Adam(head.parameters(),lr=1e-5)
    x=torch.randn(2,512,20,20,requires_grad=True);q=torch.tensor([[.8,.2],[.25,.75]],requires_grad=True)
    buffers={k:v.clone() for k,v in head.named_buffers()};params={k:v.clone() for k,v in head.named_parameters()};rng=torch.get_rng_state().clone()
    ce=detached_image_head_step(head,opt,x,q,.029158658325890714)
    assert np.isfinite(ce) and x.grad is None and q.grad is None
    assert all(torch.equal(v,buffers[k]) for k,v in head.named_buffers())
    assert torch.equal(rng,torch.get_rng_state()) and any(not torch.equal(v,params[k]) for k,v in head.named_parameters())
    assert all(int(v['step'])==1 for v in opt.state.values()) and all(p.grad is None for p in head.parameters())
    write(ROOT/'objective_verification.json',dict(passed=True,feature_and_target_detached=True,original_head_parameters_updated=True,BN_running_buffers_preserved=True,RNG_preserved=True,pre_step_gradients_cleared=True,Adam_step_once=True))


def main():
    unit();ref=read(ROOT/'study_reference.json');name=ref['name']
    a=torch.load(Path(ref['baseline_smoke_reference'])/'training_state.pt',map_location='cpu');b=torch.load(ROOT/'checks/baseline'/name/'training_state.pt',map_location='cpu')
    for key in ['model','ema','optimizer','discriminators','critic_optimizers','torch_rng','cuda_rng','numpy_rng','python_rng','latent_domain','global_step']:assert equal(a[key],b[key]),key
    del a,b;gc.collect()
    control=Path(ref['direct_control_run']);a=torch.load(control/'best_training_state.pt',map_location='cpu');b=torch.load(ROOT/'checks/active'/name/'training_state.pt',map_location='cpu')
    assert a['epoch']==28 and b['epoch']==29 and b['global_step']==a['global_step']+3 and b['ema_updates']==a['ema_updates']+3
    assert b['conditional_head'] is None and equal(a['latent_domain'],b['latent_domain'])
    old_steps={int(v['step']) for v in a['critic_optimizers'][0]['state'].values()};new_steps={int(v['step']) for v in b['critic_optimizers'][0]['state'].values()}
    assert len(old_steps)==1 and new_steps=={next(iter(old_steps))+6}
    for key in a['discriminators'][0]:
        if key.endswith('num_batches_tracked'):assert int(b['discriminators'][0][key])==int(a['discriminators'][0][key])+3
    import json
    audit=json.loads((ROOT/'checks/active'/name/'epoch_audit.jsonl').read_text().splitlines()[-1]);assert audit['image_head_pre_updates']==3 and audit['discriminator_updates']==[3]
    assert all(np.isfinite(g['domain']) and g['detection']>0 for g in audit['gradient_checks'])
    write(ROOT/'implementation_verification.json',dict(passed=True,pre_refresh_three_steps_bitwise_equal_C08=True,active_three_steps_from_paired_C08_epoch28=True,extra_head_steps=3,joint_steps=3,Student_and_EMA_updates=3,Adam_updates=6,BN_running_updates=3,active_gradient_finite=True,targets_and_FAB_unchanged=True,background_refresh_verification_reused=str(control.parent/'implementation_verification.json'),torch=torch.__version__,numpy=np.__version__,python=platform.python_version()))
    print('C09_IMPLEMENTATION_PASS',flush=True)


if __name__=='__main__':main()
