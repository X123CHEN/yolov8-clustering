"""Verify the single feature-source change and initial targets for M06."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'round01_fixed_temperature_100ep_seed11_20261104';SUITE=ROOT/'round03_ema_full_target_100ep_seed11_20261105';NAME='M06_ema25_r100_fixedT'
sys.path.insert(0,str(SUITE/'source_snapshot'))
from component_config import resolve
from new_experiments.component_ablation.latent_domain import DomainTargetCache
parser=argparse.ArgumentParser();parser.add_argument('--formal',action='store_true');args=parser.parse_args()
read=lambda p:json.loads(p.read_text())
cfg=resolve(NAME);assert cfg==read(SUITE/'configs'/f'{NAME}.json')
metadata={'experiment','title','gpu','reference_experiment','change_summary','hypothesis'}
for ref,expected in [('M04_student25_r100_fixedT','online_feature_model'),('M02_ema25_r050_fixedT','online_target_update_rate')]:
 old=read(BASE/'configs'/f'{ref}.json')
 assert {k for k in set(old)|set(cfg) if old.get(k)!=cfg.get(k) and k not in metadata}=={expected}
assert cfg['online_feature_model']=='ema' and cfg['online_target_update_rate']==1. and cfg['temperature_mode']=='fixed'
assert cfg['epochs']==100 and cfg['seed']==11 and cfg['online_warmup_epochs']==25 and cfg['online_refresh_interval']==10
files=['new_experiments/component_ablation/training.py','new_experiments/component_ablation/latent_domain.py','new_experiments/component_ablation/evaluate.py']
for f in files:assert (BASE/'source_snapshot'/f).read_bytes()==(SUITE/'source_snapshot'/f).read_bytes()
assert "feature_model = ema.ema if components['online_feature_model'] == 'ema' else model" in (SUITE/'source_snapshot'/files[0]).read_text()
ref=BASE/'M04_student25_r100_fixedT';paths=read(ref/'domain_cache/image_index.json');initial=np.load(ref/'domain_cache/epoch_000.npz')
if not args.formal:
 owners=dict(zip(paths,initial['hard'].tolist()))
 cache=DomainTargetCache(ROOT.parents[1],paths,owners,SUITE/'checks/initial_cache','soft','online',temperature_mode='fixed',target_update_rate=1.)
 actual=np.load(SUITE/'checks/initial_cache/epoch_000.npz')
 result=dict(passed=True,config_only_feature_source_change=True,secondary_M02_only_target_rate_change=True,training_clustering_evaluation_code_unchanged=True,initial_target_equal=True,temperature=cache.temperature,source='detection_ema_student',target_rate=1.)
 output=SUITE/'verification.json'
else:
 folder=SUITE/NAME;run=read(folder/'run_config.json');assert run['resolved_components']==cfg
 assert run['online_student']=='detection_ema_student' and run['smoke_steps']==0
 assert run['temperature']==111.03002952565828 and run['online_target_update_rate']==1.
 actual=np.load(folder/'domain_cache/epoch_000.npz')
 probes=[json.loads(line) for line in (folder/'gradient_checks.jsonl').read_text().splitlines()];assert probes
 assert all(np.isfinite(v) for row in probes for v in row.values() if isinstance(v,(int,float)))
 result=dict(passed=True,actual_config_matches=True,initial_target_equal=True,finite_gradient_records=len(probes),feature_source=run['online_student'],temperature=run['temperature'],target_rate=1.)
 output=SUITE/'launch_verification.json'
for name in ['centers','hard','soft','distances','temperature']:
 assert np.array_equal(actual[name],initial[name])
 with np.load(BASE/'M02_ema25_r050_fixedT/domain_cache/epoch_000.npz') as other:assert np.array_equal(actual[name],other[name])
output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(output)
