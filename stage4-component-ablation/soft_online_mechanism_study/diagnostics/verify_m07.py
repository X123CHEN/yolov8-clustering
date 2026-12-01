"""Verify center and soft-target smoothing independently on the M01 source cache."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];SUITE=ROOT/'round05_center_target050_100ep_seed11_20261105';CODE=ROOT/'round02_center_ema_100ep_seed11_20261105';BASE=ROOT/'round01_fixed_temperature_100ep_seed11_20261104/M01_student25_r050_fixedT';NAME='M07_student25_r050_fixedT_center050'
sys.path.insert(0,str(SUITE/'source_snapshot'))
from component_config import resolve
from new_experiments.component_ablation import latent_domain as ld
parser=argparse.ArgumentParser();parser.add_argument('--formal',action='store_true');args=parser.parse_args()
read=lambda p:json.loads(p.read_text())
cfg=resolve(NAME);assert cfg==read(SUITE/'configs'/f'{NAME}.json');previous=read(BASE/'run_config.json')['resolved_components'];metadata={'experiment','title','gpu','reference_experiment','change_summary','hypothesis'}
assert {k for k in set(cfg)|set(previous) if cfg.get(k)!=previous.get(k) and k not in metadata}=={'center_update_rate'}
assert cfg['center_update_rate']==cfg['online_target_update_rate']==.5
for f in ['training.py','latent_domain.py','evaluate.py']:
 rel=Path('source_snapshot/new_experiments/component_ablation')/f;assert (SUITE/rel).read_bytes()==(CODE/rel).read_bytes()
initial=np.load(BASE/'domain_cache/epoch_000.npz');paths=read(BASE/'domain_cache/image_index.json')
if args.formal:
 p=SUITE/NAME;c=read(p/'run_config.json');assert c['resolved_components']==cfg
 assert c['center_update_rate']==c['online_target_update_rate']==.5 and c['temperature']==111.03002952565828 and c['online_feature_model']=='student' and c['smoke_steps']==0
 actual=np.load(p/'domain_cache/epoch_000.npz');probes=[json.loads(x) for x in (p/'gradient_checks.jsonl').read_text().splitlines()];assert probes
 assert all(np.isfinite(v) for row in probes for v in row.values() if isinstance(v,(float,int)))
 result=dict(passed=True,initial_cache_equal=True,config_matches=True,finite_gradient_records=len(probes));output=SUITE/'launch_verification.json'
else:
 owners=dict(zip(paths,initial['hard'].tolist()));project=ROOT.parents[1]
 cache=ld.DomainTargetCache(project,paths,owners,SUITE/'checks/replay','soft','online',temperature_mode='fixed',target_update_rate=.5,center_update_rate=.5)
 actual=np.load(SUITE/'checks/replay/epoch_000.npz')
 z=np.load(BASE/'domain_cache/current_style_features.npy');s0=project/'stage0-latent_domain_analysis/results';raw=z*np.load(s0/'scaler_scale.npy')+np.load(s0/'scaler_mean.npy')
 ld.extract_style_features=lambda *a,**kw:raw
 old=np.load(BASE/'domain_cache/epoch_085.npz');cache.centers=old['centers'].copy();cache.soft=old['soft'].copy();cache.hard=old['hard'].copy()
 cache.refresh(None,95,12,0)
 assert np.allclose(cache.centers,.5*old['centers']+.5*cache.proposed_centers,atol=1e-12,rtol=0)
 distance=ld.distances(z,cache.centers);fresh=ld.membership(distance,111.03002952565828).astype(np.float32)
 expected=(.5*old['soft']+.5*fresh).astype(np.float32)
 assert np.allclose(cache.soft,expected,atol=1e-7,rtol=0) and np.array_equal(cache.hard,distance.argmin(1))
 result=dict(passed=True,initial_cache_equal=True,only_center_rate_change=True,source_code_unchanged_from_M05=True,replay_source='M01 current StyleFeatures epoch95, previous cache85',center_rate=.5,target_rate=.5,temperature=cache.temperature,center_formula_correct=True,target_formula_correct=True)
 output=SUITE/'verification.json'
for k in ['centers','hard','soft','distances','temperature']:assert np.array_equal(actual[k],initial[k])
output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(output)
