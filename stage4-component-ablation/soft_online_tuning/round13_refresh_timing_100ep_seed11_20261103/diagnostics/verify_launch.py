"""Confirm actual configurations and the first formal training batch."""
import json
import math
from datetime import datetime
from pathlib import Path

suite = Path(__file__).resolve().parents[1]
state = json.loads((suite / 'status.json').read_text())
controls = {
    'T31_soft_online_student_target050_warm23': 'round09_target_strength_100ep_seed11_20261101/T19_soft_online_dynamic_target050',
    'T32_soft_online_ema_target050_warm23': 'round12_ema_smoothing_100ep_seed11_20261103/T30_soft_online_ema_target050_warm20',
}
results = {}
for name, control in controls.items():
    job = state['jobs'][name]
    actual = json.loads((suite / name / 'run_config.json').read_text())
    planned = json.loads((suite / 'configs' / f'{name}.json').read_text())
    baseline = json.loads((suite.parent / control / 'run_config.json').read_text())
    assert actual['resolved_components'] == planned
    assert actual['cuda_visible_devices'] == str(job['gpu'])
    differences = {k: [baseline.get(k), actual.get(k)] for k in set(actual) | set(baseline)
                   if actual.get(k) != baseline.get(k)}
    assert set(differences) <= {'experiment', 'cuda_visible_devices', 'resolved_components',
                                'warmup_epochs'}, differences
    assert actual['warmup_epochs'] == 23 and actual['online_feature_model'] == baseline['online_feature_model']
    log = (suite / name / 'training.log').read_text()
    first = json.JSONDecoder().raw_decode(log[log.index('{"epoch": 1, "step": 1,'):])[0]
    assert all(math.isfinite(first[k]) for k in ('detection', 'adversarial', 'triplet', 'gradient_norm', 'total'))
    assert first['alpha_domain'] == .029158658325890714
    results[name] = dict(phase=job['phase'], gpu=job['gpu'], training_pid=job['child_pid'],
                         actual_config_matches_plan=True, first_training_batch=first,
                         direct_control=control, actual_differences={k: v for k, v in differences.items()
                                                                    if k != 'resolved_components'})
record = dict(passed=True, verified_at=datetime.now().astimezone().isoformat(), jobs=results,
              hardware_record='hardware.json', milestone_notification_screen='round13_milestone_notices')
(suite / 'launch_verification.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
assert all(name in (suite.parent / '实验总览.md').read_text() for name in controls)
print('LAUNCH_VERIFIED', {name: result['phase'] for name, result in results.items()})
