"""Audit the complete center recurrence and summarize M07 against M01."""
import csv,json
from pathlib import Path
import numpy as np
from verify_round01_epoch050 import cache,entropy,js,csv_write,jsonl
ROOT=Path(__file__).resolve().parents[1];SUITE=ROOT/'round05_center_target050_100ep_seed11_20261105';P=SUITE/'M07_student25_r050_fixedT_center050';REF=ROOT/'round01_fixed_temperature_100ep_seed11_20261104/M01_student25_r050_fixedT';OUT=SUITE/'checks/M07_final'
read=lambda p:json.loads(p.read_text());v=read(OUT/'verification.json');assert v['passed']
cfg=read(P/'run_config.json');schedule=list(range(25,100,10));audits=jsonl(P/'epoch_audit.jsonl');assert [r['epoch'] for r in audits]==list(range(1,101))
old=read(REF/'run_config.json')['resolved_components'];new=cfg['resolved_components'];metadata={'experiment','title','gpu','reference_experiment','change_summary','hypothesis'}
assert {k for k in set(old)|set(new) if old.get(k)!=new.get(k) and k not in metadata}=={'center_update_rate'}
training=(SUITE/'source_snapshot/new_experiments/component_ablation/training.py').read_text();assert "feature_model = ema.ema if components['online_feature_model'] == 'ema' else model" in training
initial=cache(P/'domain_cache/epoch_000.npz');other=cache(REF/'domain_cache/epoch_000.npz')
for k in ['centers','hard','soft','distances','temperature']:assert np.array_equal(initial[k],other[k])
assert read(P/'domain_cache/image_index.json')==read(REF/'domain_cache/image_index.json')
logs=jsonl(P/'domain_cache/refresh_metrics.jsonl');assert [x['completed_epochs'] for x in logs]==schedule
previous=initial;formula_errors=[];targets={0:initial}
for e,log in zip(schedule,logs):
 c=cache(P/f'domain_cache/epoch_{e:03d}.npz');expected=.5*previous['centers']+.5*c['proposed_centers'];error=float(np.abs(c['centers']-expected).max());assert error==0.;formula_errors.append(error)
 assert float(c['center_update_rate'])==log['center_update_rate']==.5 and float(c['target_update_rate'])==log['target_update_rate']==.5
 assert np.array_equal(c['proposed_centers'],np.array(log['proposed_centers']))
 movement=np.linalg.norm(c['centers']-previous['centers'],axis=1);proposed=np.linalg.norm(c['proposed_centers']-previous['centers'],axis=1)
 assert np.allclose(movement,log['center_movement']) and np.allclose(proposed,log['proposed_center_movement']) and np.allclose(movement,.5*proposed)
 if e==25:assert np.array_equal(c['proposed_centers'],cache(REF/'domain_cache/epoch_025.npz')['centers'])
 targets[e]=c;previous=c
for a in audits:
 e=max([0]+[e for e in schedule if e<a['epoch']]);assert a['last_refresh_epoch']==e
 assert a['discriminator_updates']==[1062] and np.isclose(a['target_entropy'],entropy(targets[e]['soft']).mean(),atol=1e-7)
fit=cache(P/'domain_cache/current_kmeans.npz');swap=np.count_nonzero(fit['labels']!=targets[85]['hard'])>np.count_nonzero(1-fit['labels']!=targets[85]['hard']);aligned=fit['centers'][::-1].copy() if swap else fit['centers']
assert bool(swap)==logs[-1]['swapped'] and np.array_equal(aligned,targets[95]['proposed_centers'])
z=np.load(P/'domain_cache/current_style_features.npy');assert np.array_equal(np.stack([np.square(z-c).sum(1) for c in targets[95]['centers']],1),targets[95]['distances'])
refresh=[];grad=[];metrics=[];evaluation=read(SUITE/'run_manifest.json')['evaluation']
for tag,folder in [('M07',P),('M01',REF)]:
 previous=cache(folder/'domain_cache/epoch_000.npz')
 for e in schedule:
  c=cache(folder/f'domain_cache/epoch_{e:03d}.npz')
  refresh.append(dict(experiment=tag,epoch=e,entropy=float(entropy(c['soft']).mean()),js=float(js(previous['soft'],c['soft']).mean()),label_change=float(np.mean(c['hard']!=previous['hard'])),center_shift=float(np.linalg.norm(c['centers']-previous['centers'])/np.linalg.norm(previous['centers'])),center_movement_mean=float(np.linalg.norm(c['centers']-previous['centers'],axis=1).mean()),cluster0=int((c['hard']==0).sum()),cluster1=int((c['hard']==1).sum())))
  previous=c
 probes=[g for a in jsonl(folder/'epoch_audit.jsonl') for g in a['gradient_checks']];assert len(probes)==400
 for lo,hi in [(21,25),(26,28),(26,30),(36,40),(46,50),(51,100)]:
  data=[g for g in probes if lo<=g['epoch']<=hi]
  assert all(np.isfinite([g['detection'],g['domain'],g['domain_det_ratio']]).all() for g in data)
  grad.append(dict(experiment=tag,first_epoch=lo,last_epoch=hi,probes=len(data),ratio_median=float(np.median([g['domain_det_ratio'] for g in data])),cosine_mean=float(np.mean([g['domain_det_cosine'] for g in data]))))
 summary={x['domain']:x for x in csv.DictReader((folder/'testing/summary.csv').open())};best=read(folder/'best_checkpoint.json')['epoch'];row=dict(experiment=tag,selected_epoch=best,selected_refreshes=','.join(str(e) for e in schedule if e<best))
 for split,domains in [('all7',evaluation['domains']),('source3',evaluation['source_domains']),('target4',evaluation['target_domains'])]:
  for metric in ['voc_map50','coco_map50','coco_map50_95']:row[split+'_'+metric]=float(np.mean([float(summary[d][metric]) for d in domains]))
 metrics.append(row)
csv_write(OUT/'refresh_comparison.csv',refresh);csv_write(OUT/'gradient_comparison.csv',grad);csv_write(OUT/'matched_metrics.csv',metrics)
v.update(center_rate=.5,center_formula_max_error=max(formula_errors),verified_center_epochs=schedule,raw_fit_alignment_and_distance_verified95=True,gradient_probes_per_arm=400,all_epoch_refresh_audit=True)
(OUT/'verification.json').write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
text=['# M07完整结果：目标平滑条件下的中心平滑','','100轮、seed11、最低源验证检测loss选第28轮检测EMA和标准单视图七域9433张评估核验通过。八次刷新中心0.5公式最大误差0，软目标0.5混合公式逐元素一致；固定T0=111.03002952565828、Student25/10、固定S0及对抗权重保持原设置。第95轮原拟合可核验编号对齐和距离。','','## 检测结果','','VOC AP50为百分数，三个集合分别按域等权平均。','','| 实验 | 所选轮 | 经历刷新 | 七域/% | 源三域/% | 未见四域/% |','|---|---:|---|---:|---:|---:|']
for r in metrics:text.append(f"| {r['experiment']} | {r['selected_epoch']} | {r['selected_refreshes']} | {100*r['all7_voc_map50']:.6f} | {100*r['source3_voc_map50']:.6f} | {100*r['target4_voc_map50']:.6f} |")
text+=['','| M07相对M01 | 七域差/百分点 | 源三域差/百分点 | 未见四域差/百分点 |','|---|---:|---:|---:|',f"| 差值 | {v['delta_pp']['all7']:+.6f} | {v['delta_pp']['source3']:+.6f} | {v['delta_pp']['target4']:+.6f} |",'', 'M07原始七域AP=0.4057118084，未达到0.41；七域和未见四域均低于M01，源三域小幅提高。M07所选28轮、M01所选27轮均只经历首次25轮刷新，不能由后期多次刷新的稳定性解释其检测差异。','','## 完整刷新轨迹','','| 轮次 | M07标签变化/% | M01标签变化/% | M07 JS | M01 JS | M07熵 | M01熵 |','|---:|---:|---:|---:|---:|---:|---:|']
for e in schedule:
 a,b=[next(x for x in refresh if x['experiment']==tag and x['epoch']==e) for tag in ['M07','M01']]
 text.append(f"| {e} | {100*a['label_change']:.3f} | {100*b['label_change']:.3f} | {a['js']:.6f} | {b['js']:.6f} | {a['entropy']:.6f} | {b['entropy']:.6f} |")
text+=['','JS相对各自上一目标，使用自然对数；中心位移、簇大小和完整梯度保留CSV。','','## 既有梯度','','| 窗口 | M07域/检测范数比 | M01范数比 | M07/M01 |','|---|---:|---:|---:|']
for lo,hi in [(21,25),(26,28),(26,30),(36,40),(46,50),(51,100)]:
 a,b=[next(x for x in grad if x['experiment']==tag and x['first_epoch']==lo and x['last_epoch']==hi) for tag in ['M07','M01']]
 text.append(f"| {lo}—{hi} | {a['ratio_median']:.6f} | {b['ratio_median']:.6f} | {a['ratio_median']/b['ratio_median']:.3f} |")
text+=['','采用已有feat3探针，域梯度已乘既定权重并经过GRL；无新增GPU探针或FAB分析。','','## 判定与阶段接续','','在目标更新率0.5条件下，叠加中心平滑提高了25/35/45轮的硬标签变化和目标JS，后期变化虽小但并非每个刷新点都优于M01；完整检测也未改善七域目标。按原计划，不支持预设叠加平滑有益。旧中心对当前特征的时滞是可能解释，尚未证明唯一原因。','','与M05/M04配对共同看，中心0.5在两个目标更新条件下均未改善七域：完整目标替换条件下下降0.203073个百分点，目标平滑条件下下降0.045243个百分点；两种条件的源域/未见域取舍不同。微小差异来自单seed，不推广为稳定收益或唯一根因。','','本轮M01—M07及既定离线诊断均已完成。没有足够证据继续扩大温度、权重、中心率、目标率或特征组合，也不重复已有GPU诊断。整理本轮结论和复现材料，保留授权空闲卡等待有依据的新任务；不把TTA协议下达标替代标准单视图训练目标。原单视图41%目标仍未达到。']
(OUT/'完整结论.md').write_text('\n'.join(text)+'\n');print('\n'.join(text))
