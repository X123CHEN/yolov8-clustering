"""Summarize complete M06 stability, gradients and matched detection outcomes."""
import csv,json
from pathlib import Path
import numpy as np
from verify_round01_epoch050 import cache,entropy,js,csv_write,jsonl
ROOT=Path(__file__).resolve().parents[1];SUITE=ROOT/'round03_ema_full_target_100ep_seed11_20261105';P=SUITE/'M06_ema25_r100_fixedT';BASE=ROOT/'round01_fixed_temperature_100ep_seed11_20261104';OUT=SUITE/'checks/M06_final'
read=lambda p:json.loads(p.read_text())
v=read(OUT/'verification.json');assert v['passed'];cfg=read(P/'run_config.json');schedule=list(range(25,100,10));audits=jsonl(P/'epoch_audit.jsonl')
assert [r['epoch'] for r in audits]==list(range(1,101))
for r in audits:
 e=max([0]+[e for e in schedule if e<r['epoch']]);assert r['last_refresh_epoch']==e
 assert r['discriminator_updates']==[1062] and np.isclose(r['target_entropy'],entropy(cache(P/f'domain_cache/epoch_{e:03d}.npz')['soft']).mean(),atol=1e-7)
for name,changed in [('M04_student25_r100_fixedT','online_feature_model'),('M02_ema25_r050_fixedT','online_target_update_rate')]:
 old=read(BASE/name/'run_config.json')['resolved_components'];now=cfg['resolved_components'];meta={'experiment','title','gpu','reference_experiment','change_summary','hypothesis'}
 assert {k for k in set(old)|set(now) if old.get(k)!=now.get(k) and k not in meta}=={changed}
 initial=cache(BASE/name/'domain_cache/epoch_000.npz');own=cache(P/'domain_cache/epoch_000.npz')
 for k in ['centers','hard','soft','distances','temperature']:assert np.array_equal(initial[k],own[k])
for filename in ['training.py','latent_domain.py','kmeans_fit.py']:
 relative=Path('source_snapshot/new_experiments/component_ablation')/filename;assert (SUITE/relative).read_bytes()==(BASE/relative).read_bytes()
fit=cache(P/'domain_cache/current_kmeans.npz');old=cache(P/'domain_cache/epoch_085.npz');last=cache(P/'domain_cache/epoch_095.npz')
swap=np.count_nonzero(fit['labels']!=old['hard'])>np.count_nonzero(1-fit['labels']!=old['hard']);center=fit['centers'][::-1].copy() if swap else fit['centers']
assert np.array_equal(center,last['centers'])
z=np.load(P/'domain_cache/current_style_features.npy');assert np.array_equal(np.stack([np.square(z-c).sum(1) for c in center],1),last['distances'])
folders={'M06':P,'M04':BASE/'M04_student25_r100_fixedT','M02':BASE/'M02_ema25_r050_fixedT'}
refresh=[];grad=[];metrics=[];evaluator=read(SUITE/'run_manifest.json')['evaluation']
for tag,folder in folders.items():
 previous=cache(folder/'domain_cache/epoch_000.npz')
 for e in schedule:
  current=cache(folder/f'domain_cache/epoch_{e:03d}.npz')
  refresh.append(dict(experiment=tag,epoch=e,entropy=float(entropy(current['soft']).mean()),js=float(js(previous['soft'],current['soft']).mean()),label_change=float(np.mean(current['hard']!=previous['hard'])),center_shift=float(np.linalg.norm(current['centers']-previous['centers'])/np.linalg.norm(previous['centers'])),cluster0=int((current['hard']==0).sum()),cluster1=int((current['hard']==1).sum())))
  previous=current
 probes=[g for a in jsonl(folder/'epoch_audit.jsonl') for g in a['gradient_checks']];assert len(probes)==400
 for lo,hi in [(21,25),(26,28),(26,30),(36,40),(46,50),(51,100)]:
  data=[g for g in probes if lo<=g['epoch']<=hi]
  for g in data:assert np.isfinite([g['detection'],g['domain'],g['domain_det_ratio']]).all()
  grad.append(dict(experiment=tag,first_epoch=lo,last_epoch=hi,probes=len(data),ratio_median=float(np.median([g['domain_det_ratio'] for g in data])),cosine_mean=float(np.mean([g['domain_det_cosine'] for g in data]))))
 summary={x['domain']:x for x in csv.DictReader((folder/'testing/summary.csv').open())};best=read(folder/'best_checkpoint.json')['epoch']
 row=dict(experiment=tag,selected_epoch=best,selected_refreshes=','.join(str(e) for e in schedule if e<best))
 for split,domains in [('all7',evaluator['domains']),('source3',evaluator['source_domains']),('target4',evaluator['target_domains'])]:
  for k in ['voc_map50','coco_map50','coco_map50_95']:row[split+'_'+k]=float(np.mean([float(summary[d][k]) for d in domains]))
 metrics.append(row)
csv_write(OUT/'refresh_comparison.csv',refresh);csv_write(OUT/'gradient_comparison.csv',grad);csv_write(OUT/'matched_metrics.csv',metrics)
own=metrics[0];deltas=[]
for ref in metrics[1:]:deltas.append(dict(reference=ref['experiment'],**{split+'_delta_pp':100*(own[split+'_voc_map50']-ref[split+'_voc_map50']) for split in ['all7','source3','target4']}))
csv_write(OUT/'matched_deltas.csv',deltas)
v.update(auxiliary_reference='M02_ema25_r050_fixedT',auxiliary_delta_pp=deltas[1],all_epoch_refresh_audit=True,full_center_refit_verified95=True,gradient_probes_per_arm=400)
(OUT/'verification.json').write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
text=['# M06完整结果：EMA轨迹稳定，七域检测未改善','','100轮、seed11、源训练12742张/验证1592张、最低源验证检测loss选第28轮检测EMA、标准七域9433张评估均核验通过。评估为原单视图协议，无TTA。全部缓存保持固定T0=111.03002952565828、目标更新率1、25/10日程，检测EMA特征及中心全量重拟合符合实际配置和执行路径；留存95轮原K-means中心与实际中心逐元素相同。','','## 检测对照','','AP为VOC AP50百分数，三个集合分别按域等权平均。','','| 实验 | 所选轮 | 经历刷新 | 七域/% | 源三域/% | 未见四域/% |','|---|---:|---|---:|---:|---:|']
for r in metrics:text.append(f"| {r['experiment']} | {r['selected_epoch']} | {r['selected_refreshes']} | {100*r['all7_voc_map50']:.6f} | {100*r['source3_voc_map50']:.6f} | {100*r['target4_voc_map50']:.6f} |")
text+=['','| M06相对对照 | 七域差/百分点 | 源三域差/百分点 | 未见四域差/百分点 |','|---|---:|---:|---:|']
for d in deltas:text.append(f"| {d['reference']} | {d['all7_delta_pp']:+.6f} | {d['source3_delta_pp']:+.6f} | {d['target4_delta_pp']:+.6f} |")
text+=['','M06七域原始AP=0.4064295365，未达到0.41；低于T02的40.958326%，也未超过直接对照M04或辅助对照M02。M06所选第28轮只经历25轮首次刷新；35轮及后续的稳定性不能解释该早期所选权重的检测差异。','','## 完整刷新轨迹','','| 轮次 | M06标签变化/% | M04标签变化/% | M02标签变化/% | M06 JS | M04 JS | M02 JS |','|---:|---:|---:|---:|---:|---:|---:|']
for e in schedule:
 a,b,c=[next(r for r in refresh if r['experiment']==tag and r['epoch']==e) for tag in ['M06','M04','M02']]
 text.append(f"| {e} | {100*a['label_change']:.3f} | {100*b['label_change']:.3f} | {100*c['label_change']:.3f} | {a['js']:.6f} | {b['js']:.6f} | {c['js']:.6f} |")
text+=['','完整熵、簇大小和中心位移保存在refresh_comparison.csv，JS使用自然对数、相对各自上一目标。','','## 既有梯度','','| 窗口 | M06域/检测范数比 | M04 | M02 |','|---|---:|---:|---:|']
for lo,hi in [(21,25),(26,28),(26,30),(36,40),(46,50),(51,100)]:
 a,b,c=[next(r for r in grad if r['experiment']==tag and r['first_epoch']==lo and r['last_epoch']==hi) for tag in ['M06','M04','M02']]
 text.append(f"| {lo}—{hi} | {a['ratio_median']:.6f} | {b['ratio_median']:.6f} | {c['ratio_median']:.6f} |")
text+=['','采用已有feat3探针的中位数，域梯度已乘既定权重且经过GRL，没有新增模型探针或FAB分析。26—28轮窗口覆盖M06首次刷新后至所选轮；梯度关联仍不是检测变化的唯一原因。','','## 事实、假设判定与接续','','事实：M06在35—95轮的硬标签变化均不超过1.860%，M04存在35/45轮约43.9%及75/85轮约13%—14%的跳变。相对M04仅聚类特征来源改为检测EMA，支持当前单seed配置下EMA特征的稳定轨迹作用。M02同样稳定，完整目标替换不必然造成大幅跳变。','','检测方面，M06相对两项对照均七域下降、源域下降而未见域上升，不支持“该稳定性变化足以改善既定七域检测目标”。三组所选权重均只经历首次刷新，后续多次更新的稳定性作用与所选检测权重分开解释。','','M05和M07的中心机制配对尚未完成全部评估，继续原训练与自动七域评估。当前完成证据不足以新增独立的特征、权重、温度或组合网格；先依据剩余完整配对结果决定下一项机制，检查已有任务避免重复。GPU1已释放，在有依据的独立任务确定前保留空闲。','','限制：单seed探索且七域反复用于探索，微小差异不能作为稳定泛化结论；没有历史EMA刷新模型快照，来源由实际配置与归档执行路径及首次几何匹配核验，不重建缺失历史权重。']
(OUT/'完整结论.md').write_text('\n'.join(text)+'\n');print('\n'.join(text))
