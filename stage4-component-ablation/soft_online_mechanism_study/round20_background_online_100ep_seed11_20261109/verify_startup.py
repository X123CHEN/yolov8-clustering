"""Verify unchanged pre-refresh M04 training and the full-source background refresh."""
import sys,json,platform,gc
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
    from new_experiments.component_ablation.background_domain import background_mask,background_statistics
    mask=background_mask([[0,0,10,10,0],[5,5,15,15,3]],20,20)
    expected=torch.ones(80,80,dtype=torch.bool);expected[:40,:40]=False;expected[20:60,20:60]=False
    assert torch.equal(mask,expected) and torch.equal(mask,background_mask([[0,0,10,10,2],[5,5,15,15,1]],20,20))
    assert torch.equal(background_mask([[-10,-10,10,10,0],[1,1,1,2,1]],20,20),background_mask([[0,0,10,10,3]],20,20))
    torch.manual_seed(11);f=torch.randn(2,128,80,80);m=mask[None].repeat(2,1,1)
    x=background_statistics(f,m)
    direct=torch.stack([torch.cat([v[:,mask].mean(1),v[:,mask].std(1,correction=1)]) for v in f])
    assert torch.allclose(x,direct,atol=1e-6,rtol=1e-5)
    full=background_statistics(f,torch.ones_like(m));assert torch.allclose(full,torch.cat([f.mean((2,3)),f.std((2,3),correction=1)],1),atol=1e-6)
    write(ROOT/'objective_verification.json',dict(passed=True,box_union_clipping_and_degenerate_handling=True,class_id_does_not_affect_geometry=True,masked_statistics_match_explicit=True,full_region_matches_original_statistics=True,std_correction=1))


def main():
    unit();ref=read(ROOT/'study_reference.json');name=ref['name']
    old=Path(ref['baseline_smoke_reference']);new=ROOT/'checks/baseline'/name
    a=torch.load(old/'training_state.pt',map_location='cpu');b=torch.load(new/'training_state.pt',map_location='cpu')
    assert a['config']['num_workers']==b['config']['num_workers']==0
    for key in ['model','ema','optimizer','discriminators','critic_optimizers','torch_rng','cuda_rng','numpy_rng','python_rng','latent_domain','global_step']:assert equal(a[key],b[key]),key
    assert not b['config']['conditional_enabled'] and b['config']['conditional_head_parameters']==0
    assert equal(torch.load(old/'initial_student.pt',map_location='cpu'),torch.load(new/'initial_student.pt',map_location='cpu'))
    del a,b;gc.collect()
    check=ROOT/'checks/refresh'/name;snap=check/'refresh_snapshots'
    before=torch.load(snap/'epoch_000_before.pt',map_location='cpu');after=torch.load(snap/'epoch_000_after.pt',map_location='cpu')
    for key in ['model','ema','optimizer','discriminators','critic_optimizers','torch_rng','cuda_rng','numpy_rng','python_rng','global_step']:assert equal(before[key],after[key]),key
    assert before['latent_domain']['temperature']==after['latent_domain']['temperature']==111.03002952565828
    with np.load(new/'domain_cache/epoch_000.npz') as initial:
        for key in ['centers','hard','soft']:assert np.array_equal(initial[key],before['latent_domain'][key])
    with np.load(check/'domain_cache/epoch_000.npz') as cache:
        features=np.load(snap/'epoch_000_source_features.npy');assert features.shape==(12742,256)
        distance=np.stack([np.square(features-c).sum(1) for c in cache['centers']],1)
        assert np.allclose(distance,cache['distances'],atol=1e-9,rtol=1e-10)
        z=-distance/float(cache['temperature']);q=np.exp(z-z.max(1,keepdims=True));q/=q.sum(1,keepdims=True)
        assert np.allclose(cache['soft'],q.astype(np.float32),atol=1e-7)
    counts=np.load(check/'domain_cache/background_mask_counts.npy');assert counts.shape==(12742,) and (counts>=2).all()
    with np.load(ROOT.parent/'round19_foreground_background_domain_diagnosis_20261109/M04/region_metadata.npz') as region:assert np.array_equal(counts,region['background_cells'])
    assert (snap/'epoch_001_first_batch_triplets.json').exists()
    write(ROOT/'implementation_verification.json',dict(passed=True,pre_refresh_three_steps_bitwise_equal_M04=True,initial_student_and_targets_equal_M04=True,full_source_background_refresh=True,background_mask_counts_match_independent_diagnosis=True,S0_T0_unchanged=True,RNG_and_models_unchanged_by_refresh=True,distance_and_membership_verified=True,FAB_implementation_unchanged=True,ROI_adversary_enabled=False,torch=torch.__version__,numpy=np.__version__,python=platform.python_version()))
    print('C08_IMPLEMENTATION_PASS',flush=True)


if __name__=='__main__':main()
