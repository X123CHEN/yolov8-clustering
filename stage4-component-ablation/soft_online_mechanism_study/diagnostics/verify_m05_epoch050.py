"""Audit M05 center smoothing and its first 50 epochs against M04."""
import csv,json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from verify_round01_epoch050 import cache,entropy,js,membership,csv_write,jsonl
ROOT=Path(__file__).resolve().parents[1];SUITE=ROOT/'round02_center_ema_100ep_seed11_20261105';P=SUITE/'M05_student25_r100_fixedT_center050';REF=ROOT/'round01_fixed_temperature_100ep_seed11_20261104/M04_student25_r100_fixedT';OUT=SUITE/'checks/epoch050';OUT.mkdir(parents=True,exist_ok=True)
read=lambda p:json.loads(p.read_text())
cfg=read(P/'run_config.json');resolved=cfg['resolved_components'];assert resolved==read(SUITE/'configs'/f'{P.name}.json')
assert (cfg['epochs'],cfg['seed'],cfg['total_batch_size'],cfg['smoke_steps'])==(100,11,12,0)
assert cfg['center_update_rate']==.5 and cfg['online_target_update_rate']==1. and cfg['online_feature_model']=='student' and cfg['online_student']=='current_non_ema_student'
assert cfg['temperature_mode']=='fixed' and cfg['temperature_multiplier']==.5 and cfg['temperature']==111.03002952565828
assert cfg['warmup_epochs']==25 and cfg['refresh_interval']==10 and cfg['scaler']=='fixed_stage0' and cfg['adversarial_weight']==.029158658325890714
old=read(REF/'run_config.json')['resolved_components'];metadata={'experiment','title','gpu','reference_experiment','change_summary','hypothesis'}
assert {k for k in set(old)|set(resolved) if old.get(k)!=resolved.get(k) and k not in metadata}=={'center_update_rate'}
training=(SUITE/'source_snapshot/new_experiments/component_ablation/training.py').read_text()
assert "feature_model = ema.ema if components['online_feature_model'] == 'ema' else model" in training
assert 'cache.refresh(feature_model, epoch, args.batch_size, args.num_workers)' in training
history=[r for r in csv.DictReader((P/'metrics/metrics_epoch.csv').open()) if int(r['epoch'])<=50];audits=[r for r in jsonl(P/'epoch_audit.jsonl') if r['epoch']<=50]
assert [int(r['epoch']) for r in history]==list(range(1,51)) and [r['epoch'] for r in audits]==list(range(1,51))
for r in history:
 assert int(r['steps'])==1062 and int(r['images_per_step'])==12 and np.isfinite([float(r[k]) for k in ['train_loss','val_loss','loss_yolo','loss_generator']]).all()
paths=read(P/'domain_cache/image_index.json');assert len(paths)==12742 and paths==read(REF/'domain_cache/image_index.json')
initial=cache(P/'domain_cache/epoch_000.npz');ref_initial=cache(REF/'domain_cache/epoch_000.npz')
for k in ['centers','hard','soft','distances','temperature']:assert np.array_equal(initial[k],ref_initial[k])
logs=[r for r in jsonl(P/'domain_cache/refresh_metrics.jsonl') if r['completed_epochs']<50];assert [r['completed_epochs'] for r in logs]==[25,35,45]
refresh=[];targets={0:initial};errors=[]
for tag,folder in [('M05',P),('M04',REF)]:
 previous=cache(folder/'domain_cache/epoch_000.npz')
 for epoch in [25,35,45]:
  c=cache(folder/f'domain_cache/epoch_{epoch:03d}.npz');q=c['soft'];h=c['hard'];center=c['centers']
  if tag=='M05':
   log=next(r for r in logs if r['completed_epochs']==epoch);proposed=c['proposed_centers'];expected=.5*previous['centers']+.5*proposed
   error=float(np.abs(center-expected).max());assert error==0.;errors.append(error)
   assert float(c['center_update_rate'])==log['center_update_rate']==.5 and float(c['target_update_rate'])==log['target_update_rate']==1.
   assert float(c['temperature'])==cfg['temperature']==log['temperature']==log['previous_temperature']
   assert np.array_equal(q,membership(c['distances'],cfg['temperature'])) and np.array_equal(h,c['distances'].argmin(1))
   assert q.shape==(12742,2) and np.isfinite(c['distances']).all() and np.allclose(q.sum(1),1,atol=1e-7)
   movement=np.linalg.norm(center-previous['centers'],axis=1);proposal_movement=np.linalg.norm(proposed-previous['centers'],axis=1)
   assert np.allclose(movement,log['center_movement']) and np.allclose(proposal_movement,log['proposed_center_movement']) and np.allclose(movement,.5*proposal_movement)
   assert np.isclose(np.linalg.norm(center-previous['centers'])/np.linalg.norm(previous['centers']),log['center_shift'])
   assert np.isclose(entropy(q).mean(),log['mean_entropy'],atol=1e-7) and np.isclose(np.mean(h!=previous['hard']),log['hard_assignment_change_rate'])
   if epoch==25:assert np.array_equal(proposed,cache(REF/'domain_cache/epoch_025.npz')['centers'])
   targets[epoch]=c
  refresh.append(dict(experiment=tag,epoch=epoch,entropy=float(entropy(q).mean()),js=float(js(previous['soft'],q).mean()),label_change=float(np.mean(h!=previous['hard'])),center_shift_relative=float(np.linalg.norm(center-previous['centers'])/np.linalg.norm(previous['centers'])),center_movement_mean=float(np.linalg.norm(center-previous['centers'],axis=1).mean()),cluster0=int((h==0).sum()),cluster1=int((h==1).sum())))
  previous=c
for a in audits:
 active=max(e for e in [0,25,35,45] if e<a['epoch'])
 assert a['last_refresh_epoch']==active and a['images_seen']==12742 and a['validation_images']==1592 and a['discriminator_updates']==[1062]
 assert a['alpha_domain']==cfg['adversarial_weight'] and a['target_temperature']==cfg['temperature'] and np.isclose(a['target_entropy'],entropy(targets[active]['soft']).mean(),atol=1e-7)
latest_logs=jsonl(P/'domain_cache/refresh_metrics.jsonl');retained=[]
if latest_logs[-1]['completed_epochs']==45:
 fit=cache(P/'domain_cache/current_kmeans.npz');previous=targets[35];swap=np.count_nonzero(fit['labels']!=previous['hard'])>np.count_nonzero(1-fit['labels']!=previous['hard'])
 assert bool(swap)==latest_logs[-1]['swapped'];center=fit['centers'][::-1].copy() if swap else fit['centers']
 assert np.array_equal(center,targets[45]['proposed_centers'])
 z=np.load(P/'domain_cache/current_style_features.npy');d=np.stack([np.square(z-c).sum(1) for c in targets[45]['centers']],1)
 assert np.array_equal(d,targets[45]['distances']);retained=[45]
grad=[]
for tag,folder in [('M05',P),('M04',REF)]:
 probes=[g for a in jsonl(folder/'epoch_audit.jsonl') if a['epoch']<=50 for g in a['gradient_checks']];assert len(probes)==200
 for g in probes:
  assert np.isfinite([g['detection'],g['domain'],g['domain_det_ratio']]).all() and np.isclose(g['domain_det_ratio'],g['domain']/max(g['detection'],1e-12))
 for phase,lo,hi in [('before',21,25),('after25',26,30),('after35',36,40),('after45',46,50)]:
  selected=[g for g in probes if lo<=g['epoch']<=hi];assert len(selected)==20
  grad.append(dict(experiment=tag,phase=phase,first_epoch=lo,last_epoch=hi,probes=len(selected),ratio_median=float(np.median([g['domain_det_ratio'] for g in selected])),detection_norm_median=float(np.median([g['detection'] for g in selected])),domain_norm_median=float(np.median([g['domain'] for g in selected])),cosine_mean=float(np.mean([g['domain_det_cosine'] for g in selected]))))
csv_write(OUT/'refresh_comparison.csv',refresh);csv_write(OUT/'gradient_comparison.csv',grad)
verification=dict(passed=True,checked_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),epochs=50,center_rate=.5,center_formula_max_error=max(errors),target_rate=1.,temperature=cfg['temperature'],feature_model='current_non_ema_student',feature_evidence='actual config and archived training call path; first fitted centers equal M04',refreshes=[25,35,45],initial_cache_equal=True,first_proposed_centers_equal_M04=True,latest_fit_alignment_and_saved_distances_exact_epochs=retained,gradient_probes_per_arm=200,decision='Continue original 100 epochs and standard seven-domain evaluation.')
(OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
text=['# M05前50轮中心平滑核验','','核验通过：各刷新实际中心精确满足`C_t=0.5*C_old+0.5*C_fit_aligned`，最大误差0；固定T0=111.03002952565828，目标更新率1，Student特征、25/10日程与既定对抗权重一致。初始目标与M04相同，首次原K-means拟合中心与M04逐元素一致。','','| 实验 | 刷新轮 | 熵 | 目标JS | 标签变化/% | 中心相对位移 | 中心绝对位移均值 | 簇0/簇1 |','|---|---:|---:|---:|---:|---:|---:|---|']
for x in refresh:text.append(f"| {x['experiment']} | {x['epoch']} | {x['entropy']:.6f} | {x['js']:.6f} | {100*x['label_change']:.3f} | {x['center_shift_relative']:.6f} | {x['center_movement_mean']:.6f} | {x['cluster0']}/{x['cluster1']} |")
text+=['','JS以自然对数计算，相对各自旧目标。相对中心位移为Frobenius范数比；绝对位移均值为两簇对齐中心的欧氏位移均值。首次以后训练轨迹已分化。','','## 既有检测／域对抗梯度','','| 阶段 | M05范数比 | M04范数比 | M05/M04 | M05余弦均值 |','|---|---:|---:|---:|---:|']
for phase in ['before','after25','after35','after45']:
 a,b=[next(x for x in grad if x['experiment']==tag and x['phase']==phase) for tag in ['M05','M04']]
 text.append(f"| {a['first_epoch']}—{a['last_epoch']} | {a['ratio_median']:.6f} | {b['ratio_median']:.6f} | {a['ratio_median']/b['ratio_median']:.3f} | {a['cosine_mean']:.6f} |")
text+=['','范数比为已乘既定权重并经过GRL的域对抗/检测梯度，来自feat3已有探针，每窗口20批；未重跑模型或分析FAB。','','## 事实与尚待验证','','中心平滑降低了35/45轮标签变化（M05为10.681%/3.579%，M04约43.89%/43.88%），但首次刷新反而改变更多硬标签（16.858%对6.718%）。中心位移减半不能直接等同于每次归属变化更小；旧中心和当前特征之间存在时滞。','','当前前50轮结果支持“后期大幅跳变减弱”这一条件性作用，不支持“所有刷新都更稳定”。M05在35轮仍有约10.7%标签变化，不能认定完全消除波动。检测收益继续由完整100轮、最低源验证检测loss选检测EMA和标准七域评估判断。缺少历史刷新模型快照，不重建早期Student；留存第45轮原拟合可核验编号对齐和距离。保持原训练，不按中途信号更改配置。']
(OUT/'前50轮诊断.md').write_text('\n'.join(text)+'\n');print('\n'.join(text))
