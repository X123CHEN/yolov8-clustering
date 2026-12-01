"""Audit the all 100 training epochs and their completed refresh caches."""
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

suite = Path(__file__).resolve().parents[1]
state = json.loads((suite / 'status.json').read_text())
training = (suite / 'source_snapshot/new_experiments/component_ablation/training.py').read_text()
assert "feature_model = ema.ema if components['online_feature_model'] == 'ema' else model" in training
assert 'cache.refresh(feature_model, epoch, args.batch_size, args.num_workers)' in training
results = {}
for name, warmup, rate, feature in [('T33_soft_online_student_target050_adv15', 25, .5, 'student'),
                                    ('T34_soft_online_ema_target050_adv15', 20, .5, 'ema')]:
    folder = suite / name
    config = json.loads((folder / 'run_config.json').read_text())
    planned = json.loads((suite / 'configs' / f'{name}.json').read_text())
    assert config['resolved_components'] == planned
    assert config['epochs'] == 100 and config['seed'] == 11 and config['smoke_steps'] == 0
    assert config['online_feature_model'] == feature
    assert config['online_student'] == ('detection_ema_student' if feature == 'ema' else 'current_non_ema_student')
    assert config['soft_assignment'] and config['online_clustering']
    assert config['warmup_epochs'] == warmup and config['refresh_interval'] == 10
    assert config['online_target_update_rate'] == rate
    assert config['temperature_mode'] == 'source_margin' and config['temperature_multiplier'] == .5
    assert config['alpha_domain'] == .021868993744418037
    rows = [r for r in csv.DictReader((folder / 'metrics/metrics_epoch.csv').open()) if int(r['epoch']) <= 100]
    audits = [json.loads(line) for line in (folder / 'epoch_audit.jsonl').read_text().splitlines()]
    audits = [r for r in audits if r['epoch'] <= 100]
    assert [int(r['epoch']) for r in rows] == list(range(1, 101))
    assert [r['epoch'] for r in audits] == list(range(1, 101))
    for r in rows:
        assert int(r['steps']) == 1062 and int(r['images_per_step']) == 12
        assert all(np.isfinite(float(r[k])) for k in ('train_loss', 'val_loss', 'loss_yolo', 'loss_triplet', 'loss_critic'))
    schedule = list(range(warmup, 100, 10))
    for r in audits:
        assert r['images_seen'] == 12742 and r['validation_images'] == 1592
        assert r['discriminator_updates'] == [1062] and r['domain_supervision_ratio'] == 1
        assert r['alpha_domain'] == .021868993744418037
        assert r['assignment_mode'] == 'soft' and r['center_update'] == 'online'
        assert r['last_refresh_epoch'] == max([0] + [e for e in schedule if e < r['epoch']])
    refreshes = [json.loads(line) for line in (folder / 'domain_cache/refresh_metrics.jsonl').read_text().splitlines()]
    refreshes = [r for r in refreshes if r['completed_epochs'] <= 100]
    assert [r['completed_epochs'] for r in refreshes] == schedule
    with np.load(folder / 'domain_cache/epoch_000.npz') as initial:
        previous = initial['soft'].copy()
        temperatures = {0: float(initial['temperature'])}
    details = []
    for r in refreshes:
        epoch = r['completed_epochs']
        with np.load(folder / f'domain_cache/epoch_{epoch:03d}.npz') as cache:
            distance, soft, hard = cache['distances'], cache['soft'], cache['hard']
            temperature = float(cache['temperature'])
            assert distance.shape == soft.shape == (12742, 2)
            expected_temperature = .5 * np.median(np.abs(distance[:, 0] - distance[:, 1]))
            assert np.isclose(temperature, expected_temperature, rtol=1e-12)
            assert np.isclose(r['temperature'], temperature) and r['median_margin_over_temperature'] == 2
            assert float(cache['target_update_rate']) == rate == r['target_update_rate']
            assert r['source_images'] == 12742 and r['next_training_epoch'] == epoch + 1
            logits = -distance / temperature
            weights = np.exp(logits - logits.max(1, keepdims=True))
            fresh = (weights / weights.sum(1, keepdims=True)).astype(np.float32)
            expected_soft = ((1-rate)*previous + rate*fresh).astype(np.float32)
            assert np.array_equal(soft, expected_soft)
            assert np.isfinite(soft).all() and (soft >= 0).all()
            assert np.allclose(soft.sum(1), 1, atol=1e-7)
            assert np.array_equal(hard, distance.argmin(1))
            counts = np.bincount(hard, minlength=2)
            assert (counts > 0).all() and counts.tolist() == r['cluster_sizes']
            actual_l1 = float(np.abs(soft-previous).sum(1).mean())
            raw_l1 = float(np.abs(fresh-previous).sum(1).mean())
            assert abs(actual_l1/raw_l1-rate) < 1e-6
            assert np.isclose(actual_l1, r['soft_assignment_drift'])
            assert np.isclose(raw_l1, r['raw_soft_assignment_drift'])
            details.append(dict(epoch=epoch, temperature=temperature, raw_l1=raw_l1,
                                actual_l1=actual_l1, ratio=actual_l1/raw_l1,
                                cluster_sizes=counts.tolist(), cache_formula_exact=True))
            previous = soft.copy()
            temperatures[epoch] = temperature
    for r in audits:
        assert np.isclose(r['target_temperature'], temperatures[r['last_refresh_epoch']])
    results[name] = dict(checked_epochs=100, actual_config_matches_plan=True,
        source_images_per_epoch=12742, steps_per_epoch=1062, alpha_domain=config['alpha_domain'],
        feature_model=feature, feature_evidence='actual run_config and frozen training call path; no per-refresh model identity field',
        refreshes=details, all_losses_finite=True, schedule_and_target_caches_verified=True)
assert state['complete']
allrows = {r['experiment'].split('_')[0]:r for r in csv.DictReader((suite.parent/'experiments.csv').open())}
def folder(key):
    row=allrows[key]
    return Path(row['suite'])/row['experiment']
protocol=json.loads((suite/'run_manifest.json').read_text())['historical_evaluation']
protocol_keys=['confidence_mode','confidence','nms_iou','score_threshold','input_shape','letterbox','tta','classes','coordinates','test_list_sha256','decoder_sha256']
base=json.loads((folder('T19')/'run_config.json').read_text())
common=['epochs','seed','num_workers','total_batch_size','train_rows','train_appearances','unique_train_images','validation_images','steps_per_epoch','train_txt','val_txt','initial_weights','optimizer','momentum','weight_decay','nominal_lr','fitted_lr','min_lr','scheduler','critic_optimizer','critic_lr','critic_betas','input_shape','phi','fp16','mosaic','mixup','fft','mixstyle','detection_weight','triplet_weight','triplet_features','best_criterion','smoke_steps','grl_schedule','scheduler_epochs','data_protocol','deterministic_algorithms','cudnn_benchmark','cudnn_deterministic','train_order']
for key in ['T02','T07','T15','T19','T21','T30','T33','T34']:
    f=folder(key)
    config=json.loads((f/'run_config.json').read_text())
    assert all(config[k]==base[k] for k in common),key
    assert config['adversarial_weight'] == (.021868993744418037 if key in ['T07','T21','T33','T34'] else .029158658325890714)
    done=json.loads((f/'completion.json').read_text())
    tested=json.loads((f/'testing/completion.json').read_text())
    assert done['epochs_completed']==100 and not done['smoke_test']
    assert tested['images']==9433 and tested['domains_completed']==7 and not tested['smoke_test']
    ev=json.loads((f/'testing/evaluation_config.json').read_text())
    assert all(ev[k]==protocol[k] for k in protocol_keys),key
    assert Path(ev['weights'])==f/'best_epoch_weights.pth'
    summary=list(csv.DictReader((f/'testing/summary.csv').open()))
    assert len(summary)==7 and len({r['domain'] for r in summary})==7
    assert sum(int(r['images']) for r in summary)==9433
    for split,domains in [('all7',protocol['domains'] if 'domains' in protocol else [r['domain'] for r in summary]),('source3',['India','Japan','United_States']),('target4',['Norway','new_Czech','new_China_Drone','new_China_MotorBike'])]:
        value=np.mean([float(r['voc_map50']) for r in summary if r['domain'] in domains])
        assert abs(value-float(allrows[key][split+'_voc_map50']))<1e-12
    if key in ('T33','T34'):
        name=allrows[key]['experiment']
        assert state['jobs'][name]['phase']=='complete'
        history=list(csv.DictReader((f/'metrics/metrics_epoch.csv').open()))
        best=json.loads((f/'best_checkpoint.json').read_text())
        assert best['epoch']==int(min(history,key=lambda r:float(r['val_loss']))['epoch'])
        assert best['val_loss']==done['best_val_loss'] and best['criterion']=='minimum val_loss'
        updates=[r['epoch'] for r in results[name]['refreshes'] if r['epoch']<best['epoch']]
        assert len(updates)==1
        results[name].update(selected_epoch=best['epoch'],updates_before_selected=updates,
            all7_voc_map50=float(allrows[key]['all7_voc_map50']),images_tested=9433,
            source_loss_selection_verified=True,goal_reached=float(allrows[key]['all7_voc_map50'])>=.41)

comparisons=[]
for left,right in [('T33','T19'),('T34','T30'),('T33','T07'),('T34','T07'),('T33','T02'),('T34','T02'),('T33','T21'),('T19','T15')]:
    comparisons.append(dict(left=left,right=right,**{split+'_pp':100*(float(allrows[left][split+'_voc_map50'])-float(allrows[right][split+'_voc_map50'])) for split in ['all7','source3','target4']}))
interaction={split+'_pp':100*(float(allrows['T33'][split+'_voc_map50'])-float(allrows['T19'][split+'_voc_map50'])-float(allrows['T21'][split+'_voc_map50'])+float(allrows['T15'][split+'_voc_map50'])) for split in ['all7','source3','target4']}
with (suite/'strength_comparisons.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(comparisons[0]));w.writeheader();w.writerows(comparisons)
record=dict(passed=True,verified_at=datetime.now().astimezone().isoformat(),standard_protocol_matches=True,
    common_training_keys=common,matched_baselines=['T02','T07','T15','T19','T21','T30'],runs=results,
    goal_reached=any(r['goal_reached'] for r in results.values()),comparisons=comparisons,
    student_strength_smoothing_interaction=interaction)
(suite/'diagnostics/final_verification.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(passed=True,comparisons=comparisons,interaction=interaction,selected_epochs={k:v['selected_epoch'] for k,v in results.items()}),ensure_ascii=False))
