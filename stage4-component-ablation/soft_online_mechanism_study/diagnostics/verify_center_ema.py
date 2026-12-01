"""Replay a real source-feature refresh and verify center smoothing and state restoration."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SUITE=ROOT/'round02_center_ema_100ep_seed11_20261105'
BASE=ROOT/'round01_fixed_temperature_100ep_seed11_20261104/M04_student25_r100_fixedT'
sys.path.insert(0,str(SUITE/'source_snapshot'))
from new_experiments.component_ablation import latent_domain as ld
from component_config import resolve

NAME='M05_student25_r100_fixedT_center050'
cfg=resolve(NAME)
assert cfg==json.loads((SUITE/'configs'/f'{NAME}.json').read_text())
previous=json.loads((BASE/'run_config.json').read_text())['resolved_components']
metadata={'experiment','title','gpu','reference_experiment','change_summary','hypothesis'}
assert {k for k in set(cfg)|set(previous) if k not in metadata and cfg.get(k)!=previous.get(k)}=={'center_update_rate'}
assert cfg['center_update_rate']==.5 and cfg['online_target_update_rate']==1 and cfg['temperature_mode']=='fixed'
paths=json.loads((BASE/'domain_cache/image_index.json').read_text())
with np.load(BASE/'domain_cache/epoch_000.npz') as data:owners=dict(zip(paths,data['hard'].tolist()))
project=ROOT.parents[1]
z=np.load(BASE/'domain_cache/current_style_features.npy')
mean=np.load(project/'stage0-latent_domain_analysis/results/scaler_mean.npy')
scale=np.load(project/'stage0-latent_domain_analysis/results/scaler_scale.npy')
raw=z*scale+mean
ld.extract_style_features=lambda student,source_paths,batch,workers: raw
with np.load(BASE/'domain_cache/epoch_085.npz') as data:old={k:data[k].copy() for k in data.files}
with np.load(BASE/'domain_cache/epoch_095.npz') as data:expected={k:data[k].copy() for k in data.files}
results={}
for label,rate in [('disabled',1.0),('center050',.5)]:
    cache=ld.DomainTargetCache(project,paths,owners,SUITE/'checks'/label,'soft','online',
        temperature_mode='fixed',target_update_rate=1.,center_update_rate=rate)
    initial=np.load(SUITE/'checks'/label/'epoch_000.npz')
    with np.load(BASE/'domain_cache/epoch_000.npz') as data:
        for k in ['centers','hard','soft','distances','temperature']:assert np.array_equal(initial[k],data[k])
    cache.centers=old['centers'];cache.hard=old['hard'];cache.soft=old['soft'];cache.temperature=float(old['temperature'])
    cache.refresh(None,95,12,0)
    assert np.allclose(cache.centers,(1-rate)*old['centers']+rate*cache.proposed_centers,rtol=0,atol=1e-12)
    d=ld.distances(z,cache.centers)
    assert np.array_equal(cache.hard,d.argmin(1))
    assert np.allclose(cache.soft,ld.membership(d,cache.temperature).astype(np.float32),atol=1e-7)
    assert cache.temperature==111.03002952565828 and cache.target_update_rate==1
    if rate==1:
        assert np.allclose(cache.centers,expected['centers'],rtol=0,atol=1e-10)
        assert np.array_equal(cache.hard,expected['hard']) and np.allclose(cache.soft,expected['soft'],atol=1e-7)
    saved=cache.state_dict()
    restored=ld.DomainTargetCache(project,paths,owners,SUITE/'checks'/(label+'_restore'),'soft','online',
        initialize=False,temperature_mode='fixed',target_update_rate=1.,center_update_rate=rate)
    restored.load_state_dict(saved)
    for k in ['centers','proposed_centers','hard','soft']:assert np.array_equal(getattr(restored,k),getattr(cache,k))
    assert restored.center_update_rate==rate and restored.last_refresh_epoch==95
    results[label]=dict(passed=True,center_rate=rate,target_rate=1.,images=len(paths),temperature=cache.temperature,
        max_center_formula_error=float(np.max(np.abs(cache.centers-((1-rate)*old['centers']+rate*cache.proposed_centers)))),
        state_restore=True)
    if rate==.5:
        original_run=ld.subprocess.run
        def permuted_fit(command,**kwargs):
            result=original_run(command,**kwargs)
            output=Path(command[command.index('--output')+1])
            with np.load(output) as data:fit={k:data[k].copy() for k in data.files}
            fit['centers']=fit['centers'][::-1];fit['labels']=1-fit['labels'];np.savez(output,**fit)
            return result
        ld.subprocess.run=permuted_fit
        restored.centers=old['centers'];restored.hard=old['hard'];restored.soft=old['soft']
        restored.refresh(None,95,12,0)
        assert np.array_equal(restored.centers,cache.centers) and np.array_equal(restored.soft,cache.soft)
        ld.subprocess.run=original_run
        results[label]['kmeans_label_permutation_invariant']=True
(SUITE/'checks/center_replay.json').write_text(json.dumps(results,indent=2)+'\n')
print('CENTER_REPLAY_PASSED')
