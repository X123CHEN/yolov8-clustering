"""Audit the first 50 training epochs and their completed refresh caches."""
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
    rows = [r for r in csv.DictReader((folder / 'metrics/metrics_epoch.csv').open()) if int(r['epoch']) <= 50]
    audits = [json.loads(line) for line in (folder / 'epoch_audit.jsonl').read_text().splitlines()]
    audits = [r for r in audits if r['epoch'] <= 50]
    assert [int(r['epoch']) for r in rows] == list(range(1, 51))
    assert [r['epoch'] for r in audits] == list(range(1, 51))
    for r in rows:
        assert int(r['steps']) == 1062 and int(r['images_per_step']) == 12
        assert all(np.isfinite(float(r[k])) for k in ('train_loss', 'val_loss', 'loss_yolo', 'loss_triplet', 'loss_critic'))
    schedule = list(range(warmup, 51, 10))
    for r in audits:
        assert r['images_seen'] == 12742 and r['validation_images'] == 1592
        assert r['discriminator_updates'] == [1062] and r['domain_supervision_ratio'] == 1
        assert r['alpha_domain'] == .021868993744418037
        assert r['assignment_mode'] == 'soft' and r['center_update'] == 'online'
        assert r['last_refresh_epoch'] == max([0] + [e for e in schedule if e < r['epoch']])
    refreshes = [json.loads(line) for line in (folder / 'domain_cache/refresh_metrics.jsonl').read_text().splitlines()]
    refreshes = [r for r in refreshes if r['completed_epochs'] <= 50]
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
    results[name] = dict(checked_epochs=50, actual_config_matches_plan=True,
        source_images_per_epoch=12742, steps_per_epoch=1062, alpha_domain=config['alpha_domain'],
        feature_model=feature, feature_evidence='actual run_config and frozen training call path; no per-refresh model identity field',
        refreshes=details, all_losses_finite=True, schedule_and_target_caches_verified=True)
record = dict(passed=True, checked_at=datetime.now().astimezone().isoformat(),
              scope='first_50_epochs_and_refreshes_through_completed_epoch_50', jobs=results,
              decision='Continue unchanged full 100 epochs and automatic seven-domain evaluation; await completion notice.')
(suite / 'diagnostics/epoch050_verification.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
lines = ['# 第十四批前50轮诊断', '',
         'T33、T34前50轮均通过核验：每轮1062步、12742张源训练图像和1592张源验证图像，训练损失有限；Soft/Online开启，对抗系数均为0.021868993744418037。', '',
         '实际配置与冻结训练调用路径核验：T33使用当前非EMA Student，T34使用当前检测EMA提取聚类特征；刷新日志本身没有逐次模型身份字段。动态温度从每次缓存距离重算，均为距离差中位数的0.5倍。', '',
         '| 实验 | 完成轮次后刷新 | 实际温度 | 原始目标L1变化 | 实际目标L1变化 | 实际/原始 |',
         '|---|---:|---:|---:|---:|---:|']
for name, result in results.items():
    for r in result['refreshes']:
        lines.append(f"| {name.split('_')[0]} | {r['epoch']} | {r['temperature']:.6f} | {r['raw_l1']:.8f} | {r['actual_l1']:.8f} | {r['ratio']:.6f} |")
lines += ['', '每次缓存软目标均与(1-r)×上次目标+r×本次距离softmax逐项一致，T33、T34比例均为0.5；两簇均非空，全部12742张源训练样本参与刷新。', '',
          'T33在完成25、35、45轮后刷新，从26、36、46轮开始使用；第50轮审计使用第45轮目标。T34在完成20、30、40、50轮后刷新，从21、31、41、51轮开始使用；第50轮训练审计使用第40轮目标，第50轮结束后的新缓存供第51轮使用。日程及训练实际使用的目标一致。', '',
          '保持现有完整100轮训练及自动七域评估，不根据中途日志AP改变方案。仅等待完成通知，不启用模型轮询。详细数值见epoch050_verification.json。', '']
(suite / 'diagnostics/前50轮诊断.md').write_text('\n'.join(lines))
print(json.dumps(record, ensure_ascii=False))
