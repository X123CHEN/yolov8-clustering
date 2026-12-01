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
for name, online, multiplier in [('T35_soft_fixed_adv2_tau0375', False, .375),
                                  ('T36_soft_online_target050_tau0375', True, .375),
                                  ('T37_soft_online_target050_tau0625', True, .625)]:
    warmup, rate, feature = 25, .5, 'student'
    folder = suite / name
    config = json.loads((folder / 'run_config.json').read_text())
    planned = json.loads((suite / 'configs' / f'{name}.json').read_text())
    assert config['resolved_components'] == planned
    assert config['epochs'] == 100 and config['seed'] == 11 and config['smoke_steps'] == 0
    assert config['online_feature_model'] == feature
    assert config['online_student'] == ('current_non_ema_student' if online else None)
    assert config['soft_assignment'] and config['online_clustering'] == online
    if online:
        assert config['warmup_epochs'] == warmup and config['refresh_interval'] == 10
        assert config['online_target_update_rate'] == rate
    assert config['temperature_mode'] == ('source_margin' if online else 'fixed')
    assert config['temperature_multiplier'] == multiplier
    assert config['alpha_domain'] == .029158658325890714
    rows = [r for r in csv.DictReader((folder / 'metrics/metrics_epoch.csv').open()) if int(r['epoch']) <= 50]
    audits = [json.loads(line) for line in (folder / 'epoch_audit.jsonl').read_text().splitlines()]
    audits = [r for r in audits if r['epoch'] <= 50]
    assert [int(r['epoch']) for r in rows] == list(range(1, 51))
    assert [r['epoch'] for r in audits] == list(range(1, 51))
    for r in rows:
        assert int(r['steps']) == 1062 and int(r['images_per_step']) == 12
        assert all(np.isfinite(float(r[k])) for k in ('train_loss', 'val_loss', 'loss_yolo', 'loss_triplet', 'loss_critic'))
    schedule = list(range(warmup, 51, 10)) if online else []
    for r in audits:
        assert r['images_seen'] == 12742 and r['validation_images'] == 1592
        assert r['discriminator_updates'] == [1062] and r['domain_supervision_ratio'] == 1
        assert r['alpha_domain'] == .029158658325890714
        assert r['assignment_mode'] == 'soft' and r['center_update'] == ('online' if online else 'fixed')
        assert r['last_refresh_epoch'] == max([0] + [e for e in schedule if e < r['epoch']])
    refresh_path = folder / 'domain_cache/refresh_metrics.jsonl'
    refreshes = [json.loads(line) for line in refresh_path.read_text().splitlines()] if refresh_path.exists() else []
    if not online:
        assert not refreshes
        assert sorted(p.name for p in (folder/'domain_cache').glob('epoch_*.npz')) == ['epoch_000.npz']
    refreshes = [r for r in refreshes if r['completed_epochs'] <= 50]
    assert [r['completed_epochs'] for r in refreshes] == schedule
    with np.load(folder / 'domain_cache/epoch_000.npz') as initial:
        previous = initial['soft'].copy()
        temperatures = {0: float(initial['temperature'])}
        initial_temperature = temperatures[0]
        initial_distance = initial['distances']
        assert np.isclose(initial_temperature, multiplier*np.median(np.abs(initial_distance[:,0]-initial_distance[:,1])), rtol=1e-12)
        assert np.isclose(initial_temperature, config['temperature'], rtol=1e-12)
        logits = -initial_distance/initial_temperature
        weights = np.exp(logits-logits.max(1,keepdims=True))
        assert np.allclose(previous, weights/weights.sum(1,keepdims=True), atol=1e-7)
        summaries = {0: dict(entropy=float(-(previous*np.log(np.maximum(previous,1e-30))).sum(1).mean()),
                            max_probability=float(previous.max(1).mean()),
                            cluster_sizes=np.bincount(initial['hard'],minlength=2).tolist())}
    details = []
    for r in refreshes:
        epoch = r['completed_epochs']
        with np.load(folder / f'domain_cache/epoch_{epoch:03d}.npz') as cache:
            distance, soft, hard = cache['distances'], cache['soft'], cache['hard']
            temperature = float(cache['temperature'])
            assert distance.shape == soft.shape == (12742, 2)
            expected_temperature = multiplier * np.median(np.abs(distance[:, 0] - distance[:, 1]))
            assert np.isclose(temperature, expected_temperature, rtol=1e-12)
            assert np.isclose(r['temperature'], temperature) and np.isclose(r['median_margin_over_temperature'], 1/multiplier, rtol=1e-12)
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
            summaries[epoch] = dict(entropy=float(-(soft*np.log(np.maximum(soft,1e-30))).sum(1).mean()),
                                    max_probability=float(soft.max(1).mean()),cluster_sizes=counts.tolist())
    for r in audits:
        assert np.isclose(r['target_temperature'], temperatures[r['last_refresh_epoch']])
        summary = summaries[r['last_refresh_epoch']]
        assert np.isclose(r['target_entropy'], summary['entropy'])
        assert np.isclose(r['target_mean_max_probability'], summary['max_probability'])
        assert r['target_cluster_sizes'] == summary['cluster_sizes']
        if not online:
            assert r['refresh_time_s'] == r['total_refresh_time_s'] == 0
    results[name] = dict(checked_epochs=50, actual_config_matches_plan=True,
        source_images_per_epoch=12742, steps_per_epoch=1062, alpha_domain=config['alpha_domain'],
        initial_temperature=initial_temperature, temperature_multiplier=multiplier, online=online,
        fixed_targets_unchanged=(not online), feature_model=feature if online else 'S0 fixed', feature_evidence='actual run_config and frozen training call path; no per-refresh model identity field',
        refreshes=details, all_losses_finite=True, schedule_and_target_caches_verified=True)
record = dict(passed=True, checked_at=datetime.now().astimezone().isoformat(),
              scope='first_50_epochs_and_refreshes_through_completed_epoch_50', jobs=results,
              decision='Continue unchanged full 100 epochs and automatic seven-domain evaluation; await completion notice.')
(suite / 'diagnostics/epoch050_verification.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
lines = ['# 第十五批前50轮诊断', '',
    '三组前50轮核验通过：每轮1062步、12742张源训练和1592张源验证图像，全部记录损失有限。实际配置与计划一致，均为完整100轮seed11，对抗权重0.029158658325890714。', '',
    '| 实验 | 模式 | 温度系数 | 初始实际温度 | 前50轮刷新 |', '|---|---|---:|---:|---|']
for name, result in results.items():
    lines.append(f"| {name.split('_')[0]} | {'Student Online' if result['online'] else 'Fixed'} | {result['temperature_multiplier']} | {result['initial_temperature']:.9f} | {[r['epoch'] for r in result['refreshes']]} |")
lines += ['', 'T35只有epoch_000缓存，无刷新记录；50轮的目标温度、熵、最大归属概率均值和簇大小均与初始缓存一致，刷新耗时为0。冻结训练调用路径仅在Online开启时刷新。', '',
    'T36/T37均在完成25、35、45轮后刷新，从26、36、46轮使用新目标；第50轮使用第45轮目标。实际配置及冻结调用路径确认使用当前非EMA Student提取源训练特征；刷新日志无独立的逐次模型身份字段。', '',
    '| 实验 | 完成轮次后刷新 | 实际温度 | 原始目标L1变化 | 实际目标L1变化 | 实际/原始 |', '|---|---:|---:|---:|---:|---:|']
for name, result in results.items():
    for r in result['refreshes']:
        lines.append(f"| {name.split('_')[0]} | {r['epoch']} | {r['temperature']:.6f} | {r['raw_l1']:.8f} | {r['actual_l1']:.8f} | {r['ratio']:.6f} |")
lines += ['', '初始软目标符合距离softmax；每次动态温度均为相应系数乘以当前距离差中位数，全部12742张源训练图像参与刷新且两簇非空。Online软目标与0.5×旧目标+0.5×新归属逐项一致，实际变化为原始变化的约50%。每轮实际目标统计与应使用缓存一致。', '',
    '保持当前100轮训练、源验证loss选权及自动标准七域评估，不依据中途AP更换方案。仅等待完成通知，不进行模型高频轮询。数值记录见epoch050_verification.json。', '']
(suite/'diagnostics/前50轮诊断.md').write_text('\n'.join(lines))
print(json.dumps(record,ensure_ascii=False))
