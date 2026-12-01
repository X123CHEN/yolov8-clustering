"""Verify actual temperature-only changes and the first formal batch."""
from pathlib import Path
from datetime import datetime
import json
import math
import numpy as np

suite = Path(__file__).resolve().parents[1]
state = json.loads((suite/'status.json').read_text())
results = {}
for name, job in state['jobs'].items():
    folder = suite/name
    rec = json.loads((folder/'experiment_record.json').read_text())
    actual = json.loads((folder/'run_config.json').read_text())
    base = json.loads((Path(rec['direct_control'])/'run_config.json').read_text())
    planned = json.loads((suite/'configs'/f'{name}.json').read_text())
    assert actual['resolved_components'] == planned
    assert actual['cuda_visible_devices'] == str(job['gpu'])
    assert actual['alpha_domain'] == .029158658325890714
    inactive = set()
    if not actual['online_clustering']:
        assert actual['online_student'] is None
        assert actual['online_feature_model'] == 'student' and actual['online_target_update_rate'] == 1.0
        inactive = {'online_feature_model', 'online_target_update_rate'}
    differences = {k:[base.get(k),actual.get(k)] for k in base.keys()|actual.keys() if base.get(k)!=actual.get(k)}
    assert set(differences) <= {'experiment','cuda_visible_devices','resolved_components','temperature','temperature_multiplier'} | inactive, differences
    assert math.isclose(actual['temperature'],base['temperature']*planned['temperature_multiplier']/.5,rel_tol=1e-12)
    with np.load(folder/'domain_cache/epoch_000.npz') as initial:
        assert math.isclose(float(initial['temperature']), actual['temperature'],rel_tol=1e-12)
        logits = -initial['distances']/actual['temperature']
        weights = np.exp(logits-logits.max(1,keepdims=True))
        assert np.allclose(initial['soft'],weights/weights.sum(1,keepdims=True),atol=1e-7)
    log = (folder/'training.log').read_text()
    first = json.JSONDecoder().raw_decode(log[log.index('{"epoch": 1, "step": 1,'):])[0]
    assert all(math.isfinite(first[k]) for k in ('detection','adversarial','triplet','gradient_norm','total'))
    assert first['alpha_domain'] == .029158658325890714
    results[name] = dict(gpu=job['gpu'],training_pid=job['child_pid'],actual_config_matches_plan=True,
        initial_temperature=actual['temperature'],initial_cache_verified=True,first_batch=first,
        direct_control=rec['direct_control'],actual_differences={k:v for k,v in differences.items() if k!='resolved_components'},
        inactive_online_fields=sorted(inactive))
(suite/'launch_verification.json').write_text(json.dumps(dict(passed=True,verified_at=datetime.now().astimezone().isoformat(),jobs=results),ensure_ascii=False,indent=2)+'\n')
print('LAUNCH_VERIFIED', {k:v['initial_temperature'] for k,v in results.items()})
