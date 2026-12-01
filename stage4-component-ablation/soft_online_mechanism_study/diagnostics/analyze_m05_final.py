"""Audit the complete center recurrence and summarize M05 against M04."""
import csv,json
from pathlib import Path
import numpy as np
from verify_round01_epoch050 import cache,entropy,js,csv_write,jsonl
ROOT=Path(__file__).resolve().parents[1];SUITE=ROOT/'round02_center_ema_100ep_seed11_20261105';P=SUITE/'M05_student25_r100_fixedT_center050';REF=ROOT/'round01_fixed_temperature_100ep_seed11_20261104/M04_student25_r100_fixedT';OUT=SUITE/'checks/M05_final'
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
 assert float(c['center_update_rate'])==log['center_update_rate']==.5 and float(c['target_update_rate'])==log['target_update_rate']==1.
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
for tag,folder in [('M05',P),('M04',REF)]:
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
text=['# M05完整结果：中心平滑的稳定性与检测取舍','','100轮、seed11、最低源验证检测loss选第28轮检测EMA和标准单视图七域9433张评估核验通过。全部八次刷新中心精确满足`C_t=0.5*C_old+0.5*C_fit_aligned`，最大误差0；固定T0=111.03002952565828、目标完整替换、Student25/10日程、固定S0及对抗权重保持既定设置。第95轮留存原拟合可核验编号对齐和实际距离。','','## 检测结果','','VOC AP50为百分数，三个集合分别按域等权平均。','','| 实验 | 所选轮 | 经历刷新 | 七域/% | 源三域/% | 未见四域/% |','|---|---:|---|---:|---:|---:|']
for r in metrics:text.append(f"| {r['experiment']} | {r['selected_epoch']} | {r['selected_refreshes']} | {100*r['all7_voc_map50']:.6f} | {100*r['source3_voc_map50']:.6f} | {100*r['target4_voc_map50']:.6f} |")
text+=['','| M05相对M04 | 七域差/百分点 | 源三域差/百分点 | 未见四域差/百分点 |','|---|---:|---:|---:|',f"| 差值 | {v['delta_pp']['all7']:+.6f} | {v['delta_pp']['source3']:+.6f} | {v['delta_pp']['target4']:+.6f} |",'', 'M05原始七域AP=0.4066938017，未达到0.41；相对M04源域下降而未见域改善。低于T02的40.958326%。所选第28轮只经历25轮首次刷新，不能用35轮之后的稳定性解释此前所选权重。','','## 完整刷新轨迹','','| 轮次 | M05标签变化/% | M04标签变化/% | M05 JS | M04 JS | M05熵 | M04熵 |','|---:|---:|---:|---:|---:|---:|---:|']
for e in schedule:
 a,b=[next(x for x in refresh if x['experiment']==tag and x['epoch']==e) for tag in ['M05','M04']]
 text.append(f"| {e} | {100*a['label_change']:.3f} | {100*b['label_change']:.3f} | {a['js']:.6f} | {b['js']:.6f} | {a['entropy']:.6f} | {b['entropy']:.6f} |")
text+=['','JS使用自然对数、相对各自上一目标，中心位移与簇分布见refresh_comparison.csv。','','## 既有梯度','','| 窗口 | M05域/检测范数比 | M04范数比 | M05/M04 |','|---|---:|---:|---:|']
for lo,hi in [(21,25),(26,28),(26,30),(36,40),(46,50),(51,100)]:
 a,b=[next(x for x in grad if x['experiment']==tag and x['first_epoch']==lo and x['last_epoch']==hi) for tag in ['M05','M04']]
 text.append(f"| {lo}—{hi} | {a['ratio_median']:.6f} | {b['ratio_median']:.6f} | {a['ratio_median']/b['ratio_median']:.3f} |")
text+=['','使用已有feat3探针的中位数，域梯度已乘既定权重并经过GRL；26—28轮覆盖M05首次刷新后至所选权重。没有重跑GPU探针或分析FAB。','','## 假设判定与接续','','事实：中心平滑减弱35/45轮及75/85轮的较大跳变；但首次25轮硬标签变化和目标JS反而大于M04。该作用依赖刷新阶段，不能概括为所有更新都更稳定。首次拟合中心和初始状态相同，实际中心平滑改变了初次几何；此后轨迹已分化。','','按原计划的判读条件，完整结果仅支持条件性稳定性作用，不支持它足以改善既定七域检测目标。未见域增益与源域下降同时记录，不能把后期轨迹与早期所选检测权重建立未经验证的因果解释。','','M07正在完成目标平滑条件下的中心机制配对；当前没有依据直接新增特征、温度、权重或中心/目标更新率组合，继续其原100轮及自动评估，待完整配对决定后续。检查未发现新的接续作业，GPU1/7当前空闲；不抢占GPU0的既有其他作业。','','限制：单seed且七域反复用于探索；没有历史刷新Student快照，当前配置和执行路径、初始匹配与首次原拟合中心用于来源核验，不重建缺失模型；TTA结果属于单独推理协议。']
(OUT/'完整结论.md').write_text('\n'.join(text)+'\n');print('\n'.join(text))
