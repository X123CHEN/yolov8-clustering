"""Audit M06's first 50 epochs and compare its two completed mechanism controls."""
import csv,json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from verify_round01_epoch050 import cache,entropy,js,membership,csv_write,jsonl
ROOT=Path(__file__).resolve().parents[1]
SUITE=ROOT/'round03_ema_full_target_100ep_seed11_20261105';NAME='M06_ema25_r100_fixedT';P=SUITE/NAME
BASE=ROOT/'round01_fixed_temperature_100ep_seed11_20261104'
OUT=SUITE/'checks/epoch050';OUT.mkdir(parents=True,exist_ok=True)
read=lambda p:json.loads(p.read_text())
cfg=read(P/'run_config.json');resolved=cfg['resolved_components'];assert resolved==read(SUITE/'configs'/f'{NAME}.json')
assert (cfg['epochs'],cfg['seed'],cfg['total_batch_size'],cfg['smoke_steps'])==(100,11,12,0)
assert cfg['online_feature_model']=='ema' and cfg['online_student']=='detection_ema_student'
assert cfg['temperature_mode']=='fixed' and cfg['temperature_multiplier']==.5 and cfg['temperature']==111.03002952565828
assert cfg['online_target_update_rate']==1. and cfg['warmup_epochs']==25 and cfg['refresh_interval']==10 and cfg['scaler']=='fixed_stage0'
assert cfg['adversarial_weight']==.029158658325890714
metadata={'experiment','title','gpu','reference_experiment','change_summary','hypothesis'}
for ref,expected in [('M04_student25_r100_fixedT','online_feature_model'),('M02_ema25_r050_fixedT','online_target_update_rate')]:
 old=read(BASE/ref/'run_config.json')['resolved_components']
 assert {k for k in set(resolved)|set(old) if resolved.get(k)!=old.get(k) and k not in metadata}=={expected}
for filename in ['training.py','latent_domain.py','kmeans_fit.py']:
 rel=Path('source_snapshot/new_experiments/component_ablation')/filename
 assert (SUITE/rel).read_bytes()==(BASE/rel).read_bytes()
training=(SUITE/'source_snapshot/new_experiments/component_ablation/training.py').read_text()
assert "feature_model = ema.ema if components['online_feature_model'] == 'ema' else model" in training
assert 'cache.refresh(feature_model, epoch, args.batch_size, args.num_workers)' in training
history=[r for r in csv.DictReader((P/'metrics/metrics_epoch.csv').open()) if int(r['epoch'])<=50]
audits=[r for r in jsonl(P/'epoch_audit.jsonl') if r['epoch']<=50]
assert [int(r['epoch']) for r in history]==list(range(1,51)) and [r['epoch'] for r in audits]==list(range(1,51))
for r in history:
 assert int(r['steps'])==1062 and int(r['images_per_step'])==12
 assert np.isfinite([float(r[k]) for k in ['train_loss','val_loss','loss_yolo','loss_generator']]).all()
folders={'M06':P,'M04':BASE/'M04_student25_r100_fixedT','M02':BASE/'M02_ema25_r050_fixedT'}
initial=cache(P/'domain_cache/epoch_000.npz');targets={0:initial}
for folder in folders.values():
 assert read(folder/'domain_cache/image_index.json')==read(P/'domain_cache/image_index.json')
 other=cache(folder/'domain_cache/epoch_000.npz')
 for k in ['centers','hard','soft','distances','temperature']:assert np.array_equal(initial[k],other[k])
logs=[r for r in jsonl(P/'domain_cache/refresh_metrics.jsonl') if r['completed_epochs']<50]
assert [r['completed_epochs'] for r in logs]==[25,35,45]
refresh=[]
for tag,folder in folders.items():
 previous=cache(folder/'domain_cache/epoch_000.npz')
 for epoch in [25,35,45]:
  current=cache(folder/f'domain_cache/epoch_{epoch:03d}.npz');q=current['soft'];h=current['hard'];centers=current['centers']
  if tag=='M06':
   log=next(x for x in logs if x['completed_epochs']==epoch)
   assert float(current['temperature'])==cfg['temperature']==log['temperature']==log['previous_temperature']
   assert float(current['target_update_rate'])==1.==log['target_update_rate']
   assert np.array_equal(q,membership(current['distances'],cfg['temperature'])) and np.array_equal(h,current['distances'].argmin(1))
   assert np.isfinite(current['distances']).all() and q.shape==(12742,2) and np.allclose(q.sum(1),1,atol=1e-7)
   assert np.isclose(entropy(q).mean(),log['mean_entropy'],atol=1e-7)
   assert np.isclose(np.mean(h!=previous['hard']),log['hard_assignment_change_rate'])
   assert np.allclose(np.linalg.norm(centers-previous['centers'],axis=1),log['center_movement'])
   assert np.isclose(np.linalg.norm(centers-previous['centers'])/np.linalg.norm(previous['centers']),log['center_shift'])
   targets[epoch]=current
   if epoch==25:
    matched=cache(folders['M02']/'domain_cache/epoch_025.npz')
    for k in ['centers','hard','distances']:assert np.array_equal(current[k],matched[k])
  refresh.append(dict(experiment=tag,epoch=epoch,entropy=float(entropy(q).mean()),js=float(js(previous['soft'],q).mean()),label_change=float(np.mean(h!=previous['hard'])),center_shift_relative=float(np.linalg.norm(centers-previous['centers'])/np.linalg.norm(previous['centers'])),center_movement_mean=float(np.linalg.norm(centers-previous['centers'],axis=1).mean()),cluster0=int((h==0).sum()),cluster1=int((h==1).sum())))
  previous=current
for r in audits:
 active=max(e for e in [0,25,35,45] if e<r['epoch'])
 assert r['last_refresh_epoch']==active and r['images_seen']==12742 and r['validation_images']==1592
 assert r['discriminator_updates']==[1062] and r['alpha_domain']==cfg['adversarial_weight'] and r['target_temperature']==cfg['temperature']
 assert np.isclose(r['target_entropy'],entropy(targets[active]['soft']).mean(),atol=1e-7)
# The currently retained raw fit verifies full-center replacement for its saved refresh.
retained=[]
all_logs=jsonl(P/'domain_cache/refresh_metrics.jsonl');latest=all_logs[-1]['completed_epochs']
if latest==45:
 with np.load(P/'domain_cache/current_kmeans.npz') as fit:
  centers=fit['centers'][::-1].copy() if all_logs[-1]['swapped'] else fit['centers'].copy()
  assert np.array_equal(centers,targets[45]['centers'])
  z=np.load(P/'domain_cache/current_style_features.npy');d=np.stack([np.square(z-c).sum(1) for c in centers],1)
  assert np.array_equal(d,targets[45]['distances'])
 retained=[45]
grad=[]
for tag,folder in folders.items():
 probes=[g for a in jsonl(folder/'epoch_audit.jsonl') if a['epoch']<=50 for g in a['gradient_checks']]
 assert len(probes)==200
 for g in probes:
  assert np.isfinite([g['detection'],g['domain'],g['domain_det_ratio']]).all()
  assert np.isclose(g['domain_det_ratio'],g['domain']/max(g['detection'],1e-12))
 for phase,lo,hi in [('before',21,25),('after25',26,30),('after35',36,40),('after45',46,50)]:
  selected=[g for g in probes if lo<=g['epoch']<=hi];assert len(selected)==20
  grad.append(dict(experiment=tag,phase=phase,first_epoch=lo,last_epoch=hi,probes=len(selected),ratio_median=float(np.median([g['domain_det_ratio'] for g in selected])),detection_norm_median=float(np.median([g['detection'] for g in selected])),domain_norm_median=float(np.median([g['domain'] for g in selected])),cosine_mean=float(np.mean([g['domain_det_cosine'] for g in selected]))))
csv_write(OUT/'refresh_comparison.csv',refresh);csv_write(OUT/'gradient_comparison.csv',grad)
verification=dict(passed=True,checked_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),epochs=50,feature_model='detection_ema_student',feature_source_evidence='resolved run config and unchanged archived execution path; first refresh geometry equals M02',center_update='full K-means refit, no center smoothing branch',retained_raw_fit_exact_epochs=retained,temperature=cfg['temperature'],target_rate=1,refreshes=[25,35,45],initial_targets_equal=True,first_refresh_geometry_equal_M02=True,gradient_probes_per_arm=200,decision='Continue original 100-epoch training and standard seven-domain evaluation.')
(OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
text=['# M06前50轮核验与机制比较','','核验通过：检测EMA聚类特征、全量K-means中心替换、固定T0=111.03002952565828、目标更新率1、25/10日程与既定对抗权重均符合配置。初始目标与M04/M02一致；首次刷新中心、距离和硬标签与M02逐元素一致。','','| 实验 | 刷新轮 | 熵 | 目标JS | 标签变化/% | 中心相对位移 | 中心绝对位移均值 | 簇0/簇1 |','|---|---:|---:|---:|---:|---:|---:|---|']
for x in refresh:text.append(f"| {x['experiment']} | {x['epoch']} | {x['entropy']:.6f} | {x['js']:.6f} | {100*x['label_change']:.3f} | {x['center_shift_relative']:.6f} | {x['center_movement_mean']:.6f} | {x['cluster0']}/{x['cluster1']} |")
text+=['','JS相对各自上一目标、采用自然对数；中心相对位移为Frobenius范数比，绝对位移均值为两个对齐中心欧氏位移的均值。相同编号由训练中的旧标签匹配确定。','','## 既有检测／域对抗梯度','','| 阶段 | M06范数比 | M04范数比 | M02范数比 | M06/M04 | M06/M02 | M06余弦均值 |','|---|---:|---:|---:|---:|---:|---:|']
for phase in ['before','after25','after35','after45']:
 a,b,c=[next(x for x in grad if x['experiment']==tag and x['phase']==phase) for tag in ['M06','M04','M02']]
 text.append(f"| {a['first_epoch']}—{a['last_epoch']} | {a['ratio_median']:.6f} | {b['ratio_median']:.6f} | {c['ratio_median']:.6f} | {a['ratio_median']/b['ratio_median']:.3f} | {a['ratio_median']/c['ratio_median']:.3f} | {a['cosine_mean']:.6f} |")
text+=['','范数比为已乘既定权重并经过GRL的域对抗／检测梯度，来自feat3已有探针，每个5轮窗口20批；没有重跑模型或分析FAB。','','## 事实与假设','','事实：M06在35/45轮标签变化约0.549%/1.860%，明显小于M04约43.89%/43.88%；M06保留完整目标替换仍未出现M04同幅度跳变。M06相对M04仅特征来源改变，这支持在当前固定温度、Student/EMA配对配置及前50轮中，检测EMA特征具有稳定轨迹的作用。M02也稳定，因此不能把M04跳变仅归因于“没有软目标平滑”。','','M06和M02首次刷新几何完全相同，目标差异可隔离为更新率1与0.5；后续特征和训练轨迹分化，后续差异包含反馈。中心、目标和特征平滑可存在交互，不据一次观测断言唯一根因。','','尚待验证：轨迹稳定是否改善完整训练后的检测。缺少历史刷新模型快照，特征来源由实际配置与执行代码验证；留存第45轮原K-means输出与缓存中心完全一致。第50轮检查不替代源验证检测loss选权和标准七域评估。保持100轮seed11原训练，完成后再比较M04与M02的七域、源域和未见域结果。']
(OUT/'前50轮诊断.md').write_text('\n'.join(text)+'\n')
print('\n'.join(text))
