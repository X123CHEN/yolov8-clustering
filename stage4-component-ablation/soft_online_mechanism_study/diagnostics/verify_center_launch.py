"""Verify smoke execution or the formal initial state for M05."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SUITE=ROOT/'round02_center_ema_100ep_seed11_20261105'
BASE=ROOT/'round01_fixed_temperature_100ep_seed11_20261104/M04_student25_r100_fixedT'
NAME='M05_student25_r100_fixedT_center050'
parser=argparse.ArgumentParser();parser.add_argument('--formal',action='store_true');args=parser.parse_args()
folder=SUITE/NAME if args.formal else SUITE/'checks/smoke'/NAME
config=json.loads((folder/'run_config.json').read_text())
assert config['center_update_rate']==.5 and config['online_target_update_rate']==1.
assert config['temperature_mode']=='fixed' and config['temperature']==111.03002952565828
assert config['warmup_epochs']==25 and config['refresh_interval']==10 and config['online_feature_model']=='student'
expected=json.loads((SUITE/'configs'/f'{NAME}.json').read_text())
actual=config['resolved_components']
assert all(actual[k]==v for k,v in expected.items() if args.formal or k!='num_workers')
assert config['smoke_refresh']==(not args.formal)
initial=np.load(BASE/'domain_cache/epoch_000.npz');cache=np.load(folder/'domain_cache/epoch_000.npz')
if args.formal:
    for k in ['centers','hard','soft','distances','temperature']:
        assert np.array_equal(initial[k],cache[k]),k
    gradients=[json.loads(line) for line in (folder/'gradient_checks.jsonl').read_text().splitlines()]
    assert gradients
    assert all(np.isfinite(v) for row in gradients for v in row.values() if isinstance(v,(float,int)))
    result=dict(passed=True,initial_cache_equal_to_M04=True,initial_gradient_records=len(gradients),center_rate=.5,target_rate=1.,temperature=config['temperature'])
    output=SUITE/'launch_verification.json'
else:
    done=json.loads((folder/'completion.json').read_text());assert done['smoke_test'] and done['epochs_completed']==1
    assert np.allclose(cache['centers'],.5*initial['centers']+.5*cache['proposed_centers'],rtol=0,atol=1e-12)
    assert float(cache['center_update_rate'])==.5 and float(cache['target_update_rate'])==1.
    rows=list(csv.DictReader((folder/'metrics/metrics_epoch.csv').open()));assert len(rows)==1
    replay=json.loads((SUITE/'checks/center_replay.json').read_text());assert all(v['passed'] for v in replay.values())
    result=dict(passed=True,smoke_completion=done,full_source_refresh_center_formula=True,center_replay=replay,only_algorithm_change='center_update_rate: 1 -> 0.5',center_rate=.5,target_rate=1.,temperature=config['temperature'])
    output=SUITE/'verification.json'
output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(output)
