"""Verify completed training and target updates through epoch 50."""
from pathlib import Path
import csv
import datetime
import json
import statistics
import subprocess
import numpy as np

suite = Path(__file__).resolve().parents[1]
root = suite.parent
read = lambda p: json.loads(p.read_text())
rows = lambda p: list(csv.DictReader(p.open()))
lines = lambda p: [json.loads(s) for s in p.read_text().splitlines()]
state = read(suite / 'status.json')
expected = {
    'T19_soft_online_dynamic_target050': (0, .5, 2., 'T15_soft_online_dynamic_warm25'),
    'T20_soft_online_dynamic_target075': (1, .75, 2., 'T15_soft_online_dynamic_warm25'),
    'T21_soft_online_dynamic_adv15': (2, 1., 1.5, 'T07_soft_fixed_adv15'),
    'T22_soft_online_dynamic_adv25': (3, 1., 2.5, 'T08_soft_fixed_adv25'),
}
apps = list(csv.DictReader(subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid', '--format=csv'], text=True).splitlines(), skipinitialspace=True))
gpus = {int(r['index']): r['uuid'] for r in csv.DictReader(subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv'], text=True).splitlines(), skipinitialspace=True)}
source = (suite / 'source_snapshot/new_experiments/component_ablation/training.py').read_text()
assert "feature_model = ema.ema if components['online_feature_model'] == 'ema' else model" in source
assert 'cache.refresh(feature_model' in source
results = {}
for name, (gpu, rate, multiplier, reference_name) in expected.items():
    f = suite / name
    cfg = read(suite / 'configs' / f'{name}.json')
    actual = read(f / 'run_config.json')
    assert actual['resolved_components'] == cfg
    assert cfg['gpu'] == gpu and actual['cuda_visible_devices'] == str(gpu)
    assert cfg['epochs'] == actual['epochs'] == 100 and actual['seed'] == 11
    assert cfg['online_feature_model'] == actual['online_feature_model'] == 'student'
    assert actual['online_student'] == 'current_non_ema_student'
    assert actual['warmup_epochs'] == 25 and actual['refresh_interval'] == 10
    assert actual['temperature_mode'] == 'source_margin' and actual['temperature_multiplier'] == .5
    assert actual['online_target_update_rate'] == rate and actual['adversarial_weight'] == multiplier * .014579329162945357
    assert actual['smoke_steps'] == 0 and not actual['smoke_refresh']
    history = rows(f / 'metrics/metrics_epoch.csv')
    assert len(history) >= 50 and [int(r['epoch']) for r in history[:50]] == list(range(1,51))
    for r in history[:50]:
        assert int(r['steps']) == 1062 and int(r['images_per_step']) == 12
        assert all(np.isfinite(float(r[k])) for k in ['train_loss','val_loss','loss_yolo','loss_triplet','loss_critic'])
    audit = lines(f / 'epoch_audit.jsonl')[:50]
    assert [a['epoch'] for a in audit] == list(range(1,51))
    for a in audit:
        due = [e for e in [25,35,45] if e < a['epoch']]
        assert a['last_refresh_epoch'] == (due[-1] if due else 0)
        assert a['images_seen'] == 12742 and a['validation_images'] == 1592
        assert a['alpha_domain'] == actual['adversarial_weight']
        assert a['assignment_mode'] == 'soft' and a['center_update'] == 'online'
    updates = [u for u in lines(f / 'domain_cache/refresh_metrics.jsonl') if u['completed_epochs'] <= 50]
    assert [u['completed_epochs'] for u in updates] == [25,35,45]
    previous = np.load(f / 'domain_cache/epoch_000.npz')['soft']
    details = []
    for u in updates:
        epoch = u['completed_epochs']
        cache = np.load(f / f'domain_cache/epoch_{epoch:03d}.npz')
        temperature = float(cache['temperature'])
        distance = cache['distances']
        assert u['source_images'] == 12742 and u['target_update_rate'] == rate
        assert abs(temperature - .5 * float(np.median(np.abs(distance[:,0]-distance[:,1])))) < 1e-9
        logits = -distance / temperature
        logits -= logits.max(1,keepdims=True)
        fresh = np.exp(logits); fresh = (fresh / fresh.sum(1,keepdims=True)).astype(np.float32)
        applied = cache['soft']
        assert np.allclose(applied, ((1-rate)*previous+rate*fresh).astype(np.float32), atol=2e-7, rtol=0)
        assert np.allclose(applied.sum(1),1,atol=2e-7,rtol=0)
        raw = float(np.abs(fresh-previous).sum(1).mean())
        drift = float(np.abs(applied-previous).sum(1).mean())
        assert abs(drift/raw-rate)<1e-6
        assert abs(drift-u['soft_assignment_drift'])<1e-7 and abs(raw-u['raw_soft_assignment_drift'])<1e-7
        assert np.array_equal(cache['hard'],distance.argmin(1))
        details.append(dict(epoch=epoch,temperature=temperature,raw_mean_l1=raw,applied_mean_l1=drift,applied_raw_ratio=drift/raw,mean_max_probability=float(applied.max(1).mean()),hard_change_rate=u['hard_assignment_change_rate']))
        previous = applied
    reference = next(root.glob('round*/'+reference_name))
    reference_rows = rows(reference / 'metrics/metrics_epoch.csv')[:25]
    maxdiff = {k:max(abs(float(a[k])-float(b[k])) for a,b in zip(history[:25],reference_rows)) for k in ['train_loss','val_loss','loss_yolo','loss_triplet','loss_critic']}
    assert max(maxdiff.values()) < 1e-6, (name,maxdiff)
    job = state['jobs'][name]
    assert job['phase']=='training'
    for k in ['worker_pid','child_pid']:
        proc=Path('/proc')/str(job[k]);assert proc.exists()
        assert str(suite) in (proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()
    assert any(int(r['pid'])==job['child_pid'] and r['gpu_uuid']==gpus[gpu] for r in apps)
    probes=[g for g in lines(f/'gradient_checks.jsonl') if g['epoch']<=50]
    results[name]=dict(epochs_completed_at_check=len(history),verified_epochs=50,gpu=gpu,gpu_uuid=gpus[gpu],worker_pid=job['worker_pid'],training_pid=job['child_pid'],feature_model='student',adversarial_weight=actual['adversarial_weight'],target_update_rate=rate,refreshes=details,first25_reference=str(reference),first25_max_absolute_loss_differences=maxdiff,gradient_ratio_median_26_30=statistics.median(g['domain_det_ratio'] for g in probes if 26<=g['epoch']<=30))
notices = subprocess.check_output(['screen','-ls'],text=True)
assert 'round09_milestone_notices' in notices
notification = read(suite/'epoch050_notification.json');assert notification['returncode']==0
result=dict(passed=True,checked_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),scope='first_50_completed_epochs_and_refreshes_25_35_45',full_100_epoch_training_preserved=True,completion_notification_screen_alive=True,model_polling=False,experiments=results)
(suite/'diagnostics/epoch050_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
report=['# 第九批50轮诊断','','四组前50轮均完整：每轮1062步、12742张源训练图像及1592张源验证图像，损失有限；实际配置、GPU映射与计划一致。后台完成通知进程存活。','','四组均在完成25、35、45轮后刷新，第26、36、46轮开始使用新目标；实际使用当前Student提取聚类特征。缓存验证动态温度为0.5×当前距离差中位数，硬标签为最近中心索引，软目标更新与配置的更新率一致。','','| 实验 | 已完成轮数 | 对抗权重 | 更新率 | 首次原始L1 | 首次实际L1 | 25/35/45轮温度 |','|---|---:|---:|---:|---:|---:|---|']
for name,r in results.items():
    first=r['refreshes'][0]
    report.append(f"| {name.split('_')[0]} | {r['epochs_completed_at_check']} | {r['adversarial_weight']:.8f} | {r['target_update_rate']} | {first['raw_mean_l1']:.6f} | {first['applied_mean_l1']:.6f} | "+' / '.join(f"{u['temperature']:.4f}" for u in r['refreshes'])+' |')
report+=['','T19/T20前25轮损失与T15一致，T21/T22前25轮分别与同权重Soft Fixed的T07/T08一致（逐项误差见JSON）。T19/T20首次刷新实际目标变化符合T15缓存回放预期；后续每次刷新也满足实际变化/原始变化分别为0.5/0.75，T21/T22为1。','', '这些核验确认配置生效和训练过程正常，不能代替最终七域检测结果。四组保持原定100轮及源验证loss选权，完成后统一评估；不按中途AP修改方案。下一阶段遵循上级后续实验安排.md中的四组Hard Online计划，进一步调整待结果讨论。','']
(suite/'diagnostics/epoch050_comparison.md').write_text('\n'.join(report))
print(json.dumps({n:{k:r[k] for k in ['epochs_completed_at_check','adversarial_weight','target_update_rate','refreshes']} for n,r in results.items()},ensure_ascii=False))
