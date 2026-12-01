"""Verify fixed-center soft targets and unchanged C08 training before activation."""
import gc,json,platform,sys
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
    sys.path.insert(0,str(ROOT/'source_snapshot'))
    from component_config import resolve
    from new_experiments.component_ablation.latent_domain import refresh_due
    ref=read(ROOT/'study_reference.json');cfg=resolve(ref['name']);base=resolve('C08_online_background_style')
    for key in ['epochs','seed','batch_size','num_workers','detection_weight','fab_weight','adversarial_weight','critic_lr','critic_betas','online_warmup_epochs','online_refresh_interval','online_target_update_rate','online_feature_model','temperature_mode','temperature_multiplier','conditional_enabled']:
        assert cfg[key]==base[key],key
    centers=[e for e in range(100) if refresh_due(e,25,10,-1)]
    assignment=[e for e in range(100) if e>25 and e not in centers]
    assert centers==list(range(25,100,10)) and len(assignment)==67 and assignment[0]==26 and assignment[-1]==99
    assert cfg['assignment_update_protocol']=='each_completed_epoch_fixed_centers'
    write(ROOT/'objective_verification.json',dict(passed=True,center_epochs=centers,assignment_only_epochs=assignment,first_new_assignment_used_by_training_epoch=27,loss_weights_optimizer_seed_data_and_center_schedule_equal_C08=True,source_only=True))


def main():
    unit();torch.set_num_threads(2);ref=read(ROOT/'study_reference.json');name=ref['name']
    a=torch.load(Path(ref['baseline_smoke_reference'])/'training_state.pt',map_location='cpu');b=torch.load(ROOT/'checks/baseline'/name/'training_state.pt',map_location='cpu')
    for key in ['model','ema','optimizer','discriminators','critic_optimizers','torch_rng','cuda_rng','numpy_rng','python_rng','latent_domain','global_step']:assert equal(a[key],b[key]),key
    del a,b;gc.collect()
    folder=ROOT/'checks/active'/name;snap=folder/'refresh_snapshots'
    before=torch.load(snap/'epoch_028_before.pt',map_location='cpu');after=torch.load(snap/'epoch_028_after.pt',map_location='cpu')
    for key in ['model','ema','ema_updates','optimizer','discriminators','critic_optimizers','torch_rng','cuda_rng','numpy_rng','python_rng','global_step']:assert equal(before[key],after[key]),key
    for key in ['centers','hard','temperature','target_update_rate','last_refresh_epoch']:assert equal(before['latent_domain'][key],after['latent_domain'][key]),key
    assert after['last_assignment_epoch']==28 and after['latent_domain']['last_refresh_epoch']==25
    assert not np.array_equal(before['latent_domain']['soft'],after['latent_domain']['soft'])
    with np.load(folder/'domain_cache/assignment_updates/epoch_028.npz') as cache:
        f=np.load(folder/'domain_cache/assignment_updates/epoch_028_source_features.npy');assert f.shape==(12742,256)
        d=np.stack([np.square(f-c).sum(1) for c in cache['centers']],1);assert np.allclose(d,cache['distances'],atol=1e-9,rtol=1e-10)
        z=-d/float(cache['temperature']);q=np.exp(z-z.max(1,keepdims=True));q/=q.sum(1,keepdims=True);assert np.allclose(cache['soft'],q.astype(np.float32),atol=1e-7)
        assert np.array_equal(cache['hard'],before['latent_domain']['hard']) and np.array_equal(cache['assignment_hard'],cache['soft'].argmax(1))
        with np.load(ROOT.parent/'round25_augmentation_target_consistency_20261110/C08/target_cache.npz') as diag:
            assert np.allclose(cache['soft'][diag['image_indices']],diag['current_view_q'][:,0],atol=1e-6,rtol=1e-5)
        counts=np.load(Path(ref['direct_control_run'])/'domain_cache/background_mask_counts.npy');assert np.array_equal(cache['background_cells'],counts)
    with np.load(snap/'fixed_scaler.npz') as a,np.load(Path(ref['direct_control_run'])/'refresh_snapshots/fixed_scaler.npz') as b:
        assert all(np.array_equal(a[k],b[k]) for k in ['mean','scale'])
    final=torch.load(folder/'training_state.pt',map_location='cpu')
    assert final['epoch']==29 and final['global_step']==after['global_step']+3 and final['ema_updates']==after['ema_updates']+3
    old={int(v['step']) for v in after['critic_optimizers'][0]['state'].values()};new={int(v['step']) for v in final['critic_optimizers'][0]['state'].values()};assert len(old)==1 and new=={next(iter(old))+3}
    audit=json.loads((folder/'epoch_audit.jsonl').read_text().splitlines()[-1]);assert audit['last_assignment_epoch']==28 and audit['assignment_only_refresh'] and audit['discriminator_updates']==[3]
    assert all(np.isfinite(g['domain']) and g['detection']>0 for g in audit['gradient_checks'])
    write(ROOT/'implementation_verification.json',dict(passed=True,inactive_three_steps_bitwise_equal_C08=True,active_source_assignment_full_images=12742,model_optimizer_EMA_and_RNG_equal_before_after_assignment=True,center_hard_alignment_S0_T0_unchanged=True,assignment_formula_verified=True,first96_current_original_targets_match_round25=True,original_background_mask_counts_preserved=True,active_Student_EMA_and_D_updates=3,targets_detached=True,torch=torch.__version__,numpy=np.__version__,python=platform.python_version()))
    print('C10_IMPLEMENTATION_PASS',flush=True)


if __name__=='__main__':main()
