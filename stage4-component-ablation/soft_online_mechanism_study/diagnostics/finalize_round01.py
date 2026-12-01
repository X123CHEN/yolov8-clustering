"""Summarize completed fixed-temperature matched interventions and their mechanisms."""
import csv,json
from pathlib import Path
import numpy as np
from verify_round01_epoch050 import cache,entropy,js,csv_write,jsonl
ROOT=Path(__file__).resolve().parents[1];SUITE=ROOT/'round01_fixed_temperature_100ep_seed11_20261104';OUT=SUITE/'checks/final';OUT.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_text())
evaluation=read(SUITE/'run_manifest.json')['evaluation']
state=read(SUITE/'status.json');assert state['complete'] and all(j['phase']=='complete' for j in state['jobs'].values())
paths=read(ROOT/'experiment_paths.json');t02=Path(paths['T02'])
def result(folder):
 done=read(folder/'completion.json');tested=read(folder/'testing/completion.json')
 assert done['epochs_completed']==100 and not done['smoke_test']
 assert tested['images']==9433 and tested['domains_completed']==7 and not tested['smoke_test']
 history=list(csv.DictReader((folder/'metrics/metrics_epoch.csv').open()));best=read(folder/'best_checkpoint.json')['epoch']
 assert len(history)==100 and int(min(history,key=lambda x:float(x['val_loss']))['epoch'])==best
 summary={x['domain']:x for x in csv.DictReader((folder/'testing/summary.csv').open())}
 row=dict(experiment=folder.name,selected_epoch=best)
 for key,domains in [('all7',evaluation['domains']),('source3',evaluation['source_domains']),('target4',evaluation['target_domains'])]:
  row[key]=float(np.mean([float(summary[d]['voc_map50']) for d in domains]))
 return row
fixed=result(t02);rows=[fixed];matches=[];refresh_rows=[];grad=[];verified={}
for name,feature,warm,rate in [('M01_student25_r050_fixedT','student',25,.5),('M02_ema25_r050_fixedT','ema',25,.5),('M03_ema20_r050_fixedT','ema',20,.5),('M04_student25_r100_fixedT','student',25,1.)]:
 p=SUITE/name;v=read(SUITE/f'checks/{name[:3]}_final/verification.json');assert v['passed']
 ref=Path(v['reference']);a=result(p);b=result(ref);rows.extend([b,a]);cfg=read(p/'run_config.json')
 assert cfg['online_feature_model']==feature and cfg['warmup_epochs']==warm and cfg['refresh_interval']==10 and cfg['online_target_update_rate']==rate
 assert cfg['online_student']==('detection_ema_student' if feature=='ema' else 'current_non_ema_student')
 meta={'experiment','title','gpu','reference_experiment','change_summary','hypothesis'};old=read(ref/'run_config.json')['resolved_components'];now=cfg['resolved_components']
 assert {k for k in set(old)|set(now) if old.get(k)!=now.get(k) and k not in meta}=={'temperature_mode'}
 assert cfg['temperature']==111.03002952565828 and cfg['adversarial_weight']==.029158658325890714
 assert (cfg['epochs'],cfg['seed'],cfg['total_batch_size'],cfg['smoke_steps'])==(100,11,12,0)
 matches.append(dict(experiment=name,reference=ref.name,selected_epoch=a['selected_epoch'],selected_refreshes=','.join(map(str,v['selected_refreshes'])),**{f'{k}_delta_direct_pp':100*(a[k]-b[k]) for k in ['all7','source3','target4']},**{f'{k}_delta_T02_pp':100*(a[k]-fixed[k]) for k in ['all7','source3','target4']},goal_reached=a['all7']>=.41))
 previous=cache(p/'domain_cache/epoch_000.npz');previous_ref=cache(ref/'domain_cache/epoch_000.npz')
 for k in ['centers','hard','soft','distances','temperature']:assert np.array_equal(previous[k],previous_ref[k])
 logs=jsonl(p/'domain_cache/refresh_metrics.jsonl');assert [x['completed_epochs'] for x in logs]==list(range(warm,100,10))
 for e in range(warm,100,10):
  c=cache(p/f'domain_cache/epoch_{e:03d}.npz');d=cache(ref/f'domain_cache/epoch_{e:03d}.npz')
  if e==warm:
   for k in ['centers','hard','distances']:assert np.array_equal(c[k],d[k])
  refresh_rows.append(dict(experiment=name,epoch=e,temperature=float(c['temperature']),reference_temperature=float(d['temperature']),entropy=float(entropy(c['soft']).mean()),reference_entropy=float(entropy(d['soft']).mean()),js=float(js(previous['soft'],c['soft']).mean()),reference_js=float(js(previous_ref['soft'],d['soft']).mean()),label_change=float(np.mean(c['hard']!=previous['hard'])),cluster0=int((c['hard']==0).sum()),cluster1=int((c['hard']==1).sum())))
  previous,previous_ref=c,d
 for arm,folder in [('fixed',p),('dynamic',ref)]:
  probes=[g for audit in jsonl(folder/'epoch_audit.jsonl') for g in audit['gradient_checks']]
  for phase,lo,hi in [('before',warm-4,warm),('first_after',warm+1,warm+5),('second_after',warm+11,warm+15),('late',51,100)]:
   selected=[g for g in probes if lo<=g['epoch']<=hi]
   grad.append(dict(experiment=name,arm=arm,phase=phase,first_epoch=lo,last_epoch=hi,n=len(selected),ratio_median=float(np.median([g['domain_det_ratio'] for g in selected])),cosine_mean=float(np.mean([g['domain_det_cosine'] for g in selected]))))
 verified[name]=dict(passed=True,epochs=100,images=9433,selected_epoch=a['selected_epoch'],selected_refreshes=v['selected_refreshes'],initial_and_first_refresh_geometry_equal=True,only_temperature_change=True)
csv_write(OUT/'metrics.csv',rows);csv_write(OUT/'matched_deltas.csv',matches);csv_write(OUT/'refresh_comparison.csv',refresh_rows);csv_write(OUT/'gradient_comparison.csv',grad)
(OUT/'verification.json').write_text(json.dumps(dict(passed=True,experiments=verified,goal_reached=any(x['goal_reached'] for x in matches)),ensure_ascii=False,indent=2)+'\n')
text=['# 固定实际温度：完整配对结果','','四组均完成100轮、seed11和标准七域9433张评估；最低源验证检测loss选择检测EMA。四组均未达到原始七域AP≥0.41，最高M04为40.872453%，低于T02的40.958326%。','','## 检测结果','','AP50为百分数；七域、源三域、未见四域分别按域等权平均。','','| 实验 | 所选轮 | 七域 | 源三域 | 未见四域 |','|---|---:|---:|---:|---:|']
for x in rows:text.append(f"| {x['experiment'].split('_')[0]} | {x['selected_epoch']} | {100*x['all7']:.6f} | {100*x['source3']:.6f} | {100*x['target4']:.6f} |")
text+=['','差值单位：百分点。T02为固定软目标参考，不是每组的单变量直接对照。','','| 实验/直接对照 | 所选权重经历刷新 | 七域差 | 源域差 | 未见域差 | 对T02七域差 | 对T02源域差 | 对T02未见域差 |','|---|---|---:|---:|---:|---:|---:|---:|']
for x in matches:text.append(f"| {x['experiment'][:3]}/{x['reference'].split('_')[0]} | {x['selected_refreshes']} | {x['all7_delta_direct_pp']:+.6f} | {x['source3_delta_direct_pp']:+.6f} | {x['target4_delta_direct_pp']:+.6f} | {x['all7_delta_T02_pp']:+.6f} | {x['source3_delta_T02_pp']:+.6f} | {x['target4_delta_T02_pp']:+.6f} |")
text+=['','## 温度、目标与梯度','','四组T0全程为111.03002952565828；初始目标与直接对照一致，首次刷新中心/距离/硬标签也完全一致。实际Student/EMA来源、25或20轮首次刷新、间隔10轮、目标更新率0.5或1及对抗权重均符合配置。首次目标差异可隔离为温度改变，后续已包含训练反馈。','','| 实验 | 首次刷新 | 固定熵/动态熵 | 固定JS/动态JS | 首次后5轮梯度比倍数 | 51—100轮梯度比倍数 |','|---|---:|---|---|---:|---:|']
for name in state['jobs']:
 x=next(x for x in refresh_rows if x['experiment']==name);g={(a['arm'],a['phase']):a for a in grad if a['experiment']==name}
 first=g['fixed','first_after']['ratio_median']/g['dynamic','first_after']['ratio_median'];late=g['fixed','late']['ratio_median']/g['dynamic','late']['ratio_median']
 text.append(f"| {name[:3]} | {x['epoch']} | {x['entropy']:.6f}/{x['reference_entropy']:.6f} | {x['js']:.6f}/{x['reference_js']:.6f} | {first:.3f} | {late:.3f} |")
text+=['','JS使用自然对数。梯度比为已有feat3探针中加权且经过GRL的域对抗/检测梯度范数比中位数。完整逐刷新与窗口指标见本目录CSV。','','## 假设判定','','事实：固定实际温度使首次目标更尖锐、JS更大，首次后5轮的域对抗/检测梯度比提高约1.11—1.26倍。四组七域两升两降，未见四域三降一升，均低于T02七域。','','判定：支持温度重标定会改变软监督与对抗信号；不支持关闭重标定就能普遍改善检测。M01、M03触发计划中“目标/梯度改变但配对七域未改善”的否定条件；M02、M04仅表现为源域改善伴随未见域下降的条件性取舍。停止温度细扫。','','M01/M04在Student条件下仅目标更新率不同，平滑组后期跳变较小，但两组所选27/31轮均只经历首次25轮刷新。M02/M03在EMA条件下仅首次刷新时机不同，所选32/26轮分别只经历25/20轮刷新；不能将后续稳定性或更多刷新解释为这些早期所选权重的收益。','','## 下一步','','M05在GPU7验证中心更新率0.5（直接对照M04）；M06在GPU1验证EMA特征、目标完整替换（直接对照M04，辅助对照M02）。标准化诊断在独立目录复用已完成checkpoint，依据相同特征上的几何变化决定是否开展单项距离验证，不根据未见AP选择参数。100轮、seed11、源验证loss选检测EMA及七域协议不变。','','## 限制','','结果来自单seed探索，七域曾反复用于调参；小幅差异不能作为跨seed结论。缺少历史刷新前后Student快照，best/last EMA或第100轮梯度不能重建早期机制。后期漂移与所选早期权重的检测变化分开解释。']
(OUT/'完整结论.md').write_text('\n'.join(text)+'\n')
print('\n'.join(text))
