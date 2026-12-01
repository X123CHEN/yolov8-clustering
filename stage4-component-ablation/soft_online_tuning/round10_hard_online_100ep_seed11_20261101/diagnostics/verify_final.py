from pathlib import Path
import csv,json,datetime,math
import numpy as np
root=Path('/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_tuning')
suite=root/'round10_hard_online_100ep_seed11_20261101'
read=lambda p:json.loads(p.read_text())
rows=lambda p:list(csv.DictReader(p.open()))
lines=lambda p:[json.loads(l) for l in p.read_text().splitlines()]
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def writecsv(p,data):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
allrows={r['experiment'].split('_')[0]:r for r in rows(root/'experiments.csv')}
def folder(id):r=allrows[id];return Path(r['suite'])/r['experiment']
state=read(suite/'status.json');assert state['complete']
protocol=read(suite/'run_manifest.json')['historical_evaluation']
keys=['confidence_mode','confidence','nms_iou','score_threshold','input_shape','letterbox','tta','classes','coordinates','test_list_sha256','decoder_sha256']
common=['epochs','seed','num_workers','total_batch_size','train_rows','train_appearances','unique_train_images','validation_images','steps_per_epoch','train_txt','val_txt','initial_weights','optimizer','momentum','weight_decay','nominal_lr','fitted_lr','min_lr','scheduler','critic_optimizer','critic_lr','critic_betas','input_shape','phi','fp16','mosaic','mixup','fft','mixstyle','detection_weight','adversarial_weight','triplet_weight','triplet_features','best_criterion','smoke_steps','grl_schedule','scheduler_epochs','data_protocol','deterministic_algorithms','cudnn_benchmark','cudnn_deterministic','train_order']
baseline=read(folder('T05')/'run_config.json')
verified={}
for name,job in state['jobs'].items():
 f=suite/name;id=name.split('_')[0];cfg=read(suite/'configs'/f'{name}.json');c=read(f/'run_config.json')
 assert job['phase']=='complete' and job['epochs_completed']==100
 done=read(f/'completion.json');test=read(f/'testing/completion.json')
 assert done['epochs_completed']==100 and not done['smoke_test']
 assert test['images']==9433 and test['domains_completed']==7 and not test['smoke_test']
 actual=read(f/'testing/evaluation_config.json');assert all(actual[k]==protocol[k] for k in keys)
 assert Path(actual['weights'])==f/'best_epoch_weights.pth'
 assert c['resolved_components']==cfg and all(c[k]==baseline[k] for k in common)
 assert c['kmeans']==dict(K=2,init='k-means++',n_init=10,random_state=2,max_iter=300,tol=1e-4,algorithm='lloyd')
 assert not c['soft_assignment'] and c['online_clustering'] and c['domain_loss']=='hard_ce_mean'
 assert c['mode']=='hard' and c['temperature_mode']=='fixed' and c['adversarial_weight']==.029158658325890714
 assert c['online_feature_model']==cfg['online_feature_model']
 assert c['online_student']==('detection_ema_student' if cfg['online_feature_model']=='ema' else 'current_non_ema_student')
 h=rows(f/'metrics/metrics_epoch.csv');assert [int(r['epoch']) for r in h]==list(range(1,101))
 assert all(int(r['steps'])==1062 and all(math.isfinite(float(r[k])) for k in ['train_loss','val_loss','loss_yolo','loss_triplet','loss_critic']) for r in h)
 b=read(f/'best_checkpoint.json');assert b['epoch']==int(min(h,key=lambda r:float(r['val_loss']))['epoch'])
 assert b['val_loss']==done['best_val_loss'] and b['criterion']=='minimum val_loss'
 warmup=cfg['online_warmup_epochs'];schedule=list(range(warmup,100,10))
 updates=lines(f/'domain_cache/refresh_metrics.jsonl');assert [u['completed_epochs'] for u in updates]==schedule
 with np.load(f/'domain_cache/epoch_000.npz') as cache:prev=cache['hard'].copy()
 for u in updates:
  assert u['source_images']==12742 and u['temperature_mode']=='fixed'
  with np.load(f/f"domain_cache/epoch_{u['completed_epochs']:03d}.npz") as cache:
   hard=cache['hard'];assert np.array_equal(hard,cache['distances'].argmin(1)) and np.isfinite(cache['distances']).all()
   assert np.bincount(hard,minlength=2).tolist()==u['cluster_sizes'] and min(u['cluster_sizes'])>0
   assert abs(float(np.mean(hard!=prev))-u['hard_assignment_change_rate'])<1e-12
   prev=hard.copy()
 audit=lines(f/'epoch_audit.jsonl');assert [a['epoch'] for a in audit]==list(range(1,101))
 for a in audit:
  prior=[e for e in schedule if e<a['epoch']]
  assert a['last_refresh_epoch']==(prior[-1] if prior else 0)
  assert a['alpha_domain']==c['adversarial_weight'] and a['images_seen']==12742 and a['validation_images']==1592
  assert a['assignment_mode']=='hard' and a['center_update']=='online'
 summary=rows(f/'testing/summary.csv');assert len(summary)==7 and len({r['domain'] for r in summary})==7 and sum(int(r['images']) for r in summary)==9433
 value=sum(float(r['voc_map50']) for r in summary)/7
 assert abs(value-float(allrows[id]['all7_voc_map50']))<1e-12
 verified[name]=dict(epochs_completed=100,images_tested=9433,selected_epoch=b['epoch'],source_loss_selects_ema=True,updates_before_selected=[e for e in schedule if e<b['epoch']],selected_checkpoint_has_online_effect=b['epoch']>warmup,all7_voc_map50=value,goal_reached=value>=.41,feature_model=c['online_feature_model'],refresh_epochs=schedule,all_saved_hard_labels_match_argmin=True)
# Baseline and paired Soft runs must use the same data, training and test protocol.
for id in ['T05','T02','T13','T15','T16','T17']:
 f=folder(id);c=read(f/'run_config.json');ev=read(f/'testing/evaluation_config.json');done=read(f/'testing/completion.json')
 assert all(c[k]==baseline[k] for k in common),(id,'common protocol')
 assert all(ev[k]==protocol[k] for k in keys),(id,'evaluation')
 assert done['images']==9433 and done['domains_completed']==7 and not done['smoke_test']
 assert read(f/'completion.json')['epochs_completed']==100
pairs=[('T23','T13','Student',20),('T24','T15','Student',25),('T25','T16','EMA',20),('T26','T17','EMA',25)]
factorial=[]
for cid,did,feature,warmup in pairs:
 c=read(folder(cid)/'run_config.json');d=read(folder(did)/'run_config.json')
 for k in ['warmup_epochs','refresh_interval','online_student','adversarial_weight','kmeans']:
  assert c[k]==d[k],(cid,did,k)
 for split in ['all7','target4','source3']:
  a,b,ch,ds=[float(allrows[id][split+'_voc_map50'])*100 for id in ['T05','T02',cid,did]]
  factorial.append(dict(hard_online=cid,soft_online=did,feature_model=feature,warmup_epochs=warmup,split=split,A_hard_fixed_percent=a,B_soft_fixed_percent=b,C_hard_online_percent=ch,D_soft_online_percent=ds,soft_fixed_gain_pp=b-a,online_hard_gain_pp=ch-a,online_soft_gain_pp=ds-b,soft_online_gain_pp=ds-ch,joint_gain_pp=ds-a,interaction_pp=(ds-b)-(ch-a)))
writecsv(suite/'factorial_comparisons.csv',factorial)
bydomain={id:{r['domain']:float(r['voc_map50'])*100 for r in rows(folder(id)/'testing/summary.csv')} for id in ['T05','T02','T13','T15','T16','T17','T23','T24','T25','T26']}
domainrows=[]
for cid,did,feature,warmup in pairs:
 for domain in bydomain[cid]:
  a,b,c,d=[bydomain[id][domain] for id in ['T05','T02',cid,did]]
  domainrows.append(dict(hard_online=cid,soft_online=did,domain=domain,A=a,B=b,C=c,D=d,online_hard_gain_pp=c-a,online_soft_gain_pp=d-b,soft_online_gain_pp=d-c,interaction_pp=(d-b)-(c-a)))
writecsv(suite/'factorial_domain_comparisons.csv',domainrows)
save(suite/'diagnostics/final_verification.json',dict(passed=True,verified_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),standard_protocol_matches=True,matched_common_training_keys=common,paired_baselines_verified=['T05','T02','T13','T15','T16','T17'],runs=verified,all_selected_checkpoints_have_one_online_refresh=all(len(r['updates_before_selected'])==1 for r in verified.values()),goal_reached=any(r['goal_reached'] for r in verified.values())))
report=['# 第十批Hard Online与Soft四格消融结论','','四组均正常完成100轮seed11训练和标准七域9433张评估。实际配置、全部刷新缓存、整数标签、特征来源调用配置、源验证loss选权及评估协议通过核验；T05/T02和四个配对Soft Online的共同协议匹配。见diagnostics/final_verification.json。','','## 完整结果','','| 实验 | 特征/首次更新 | 七域VOC/% | 未见四域VOC/% | 源三域VOC/% | best轮次 |','|---|---|---:|---:|---:|---:|']
for id,desc in [('T05','Hard Fixed'),('T02','Soft Fixed'),('T23','Hard Student/20'),('T24','Hard Student/25'),('T25','Hard EMA/20'),('T26','Hard EMA/25'),('T13','Soft Student/20'),('T15','Soft Student/25'),('T16','Soft EMA/20'),('T17','Soft EMA/25')]:
 r=allrows[id];report.append('| '+id+' | '+desc+' | '+' | '.join(f"{float(r[x+'_voc_map50'])*100:.6f}" for x in ['all7','target4','source3'])+' | '+r['selected_epoch']+' |')
report+=['','## 七域四格消融','','A=T05 Hard Fixed，B=T02 Soft Fixed，C=本批Hard Online，D=配对Soft Online。共同对抗权重0.029158658325890714，间隔10轮；Soft Online使用源距离动态温度，Hard温度仅为无效于硬监督的缓存诊断参数。所有增量单位为百分点。','','| C/D | Online在Hard下 C−A | Online在Soft下 D−B | Soft在Online下 D−C | 交互 D−B−C+A |','|---|---:|---:|---:|---:|']
for r in factorial:
 if r['split']=='all7':report.append(f"| {r['hard_online']}/{r['soft_online']} | {r['online_hard_gain_pp']:+.6f} | {r['online_soft_gain_pp']:+.6f} | {r['soft_online_gain_pp']:+.6f} | {r['interaction_pp']:+.6f} |")
report+=['','Soft在Fixed下的增量B−A为+0.772813个百分点。四个Hard Online的七域均高于T05，提供当前配方、当前seed下Online单组件正向证据；最好的T25为40.592598%，较T05提高0.407084个百分点。四个D也都高于对应C，但都低于B，四组七域交互项均为负。当前证据支持两组件收益依赖彼此状态，不能将单组件增量直接相加，也不能把联合模型高于Hard基座等同于Online在Soft上有增量。','','## 域间取舍','','| 配对 | Hard下Online：未见四域 | Hard下Online：源三域 | Soft下Online：未见四域 | Soft下Online：源三域 |','|---|---:|---:|---:|---:|']
for cid,did,_,_ in pairs:
 t=next(r for r in factorial if r['hard_online']==cid and r['split']=='target4');src=next(r for r in factorial if r['hard_online']==cid and r['split']=='source3')
 report.append(f"| {cid}/{did} | {t['online_hard_gain_pp']:+.6f} | {src['online_hard_gain_pp']:+.6f} | {t['online_soft_gain_pp']:+.6f} | {src['online_soft_gain_pp']:+.6f} |")
report+=['','T25的源三域提高0.938661个百分点，未见四域仅提高0.008402个百分点，七域提升主要来自源域，不能据此声称未见域泛化明显改善。T23未见四域增量+0.124194个百分点，T26则为−0.063926个百分点。七域排序与未见域排序并不一致。','', 'Soft Online相对Hard Online，四组未见四域均提高（+0.499208至+0.817147个百分点），源三域均降低（−0.625055至−0.103718个百分点）。相比Soft Fixed，Online带来的源三域下降在四组都存在；Student/25和EMA/25在未见域上的交互项为正，而七域交互仍为负，需区分评价域集合。','','## 日程、EMA与选权','','Student下首次20→25轮，七域仅提高0.008569个百分点；EMA下20→25轮反而下降0.358241个百分点。20轮首次刷新时EMA较Student提高0.259017个百分点，25轮时EMA较Student下降0.107793个百分点。不能将晚刷新和EMA视为稳定、可叠加的改进。','', 'T23/T24/T25/T26分别选中26/29/29/29轮，均受到首次20或25轮刷新影响，并且只经历一次刷新。配对Soft Online的选中权重也只受首次刷新影响；完成30轮后的更新不能影响第30轮已选权重。50轮诊断观察到EMA在后续更新时标签更平稳，这些较晚刷新尚未作用于本批best权重，不能用它们直接解释最终best AP差异。','','## 当前结论与后续讨论','','本批仍未达七域VOC AP50≥41%。全局最高保持T02 Soft Fixed 40.958326%，Online最高保持T19 Soft Online 40.856744%；本批Hard Online最高T25 40.592598%。Online单组件已有匹配对照下的正向证据，下一步更值得研究Soft与Online联合时的目标更新扰动及源域损失，而非继续机械扩展Hard日程。','', '优先候选仍是：在T19条件下仅将更新率0.5降为0.25；或保持0.5，仅把首次刷新25轮改为20轮。后者可与T13/T15/T19组成更新率与首次时机的配对。T25的EMA/20结果可支持将EMA与适度软目标平滑作为后续交互候选，但本次EMA在Soft下的表现没有证明该组合必然更好。候选尚未启动，进一步实验等待用户讨论。','', '四格统计和逐域明细分别见factorial_comparisons.csv、factorial_domain_comparisons.csv。','','## 解释范围','','这些是共同选权规则下的最终模型对比，各组best轮次不完全一致；单seed且七域测试反复用于搜索，微小差值和交互符号不能视为跨seed统计结论。历史原始权重Hard Fixed为40.541222%，T25比它高0.051376个百分点，但该比较同时改变权重，不能用于归因Online；Online增量应采用同权重T05。','']
(suite/'第十批结论.md').write_text('\n'.join(report))
print(json.dumps(dict(passed=True,results=verified,all7_factorial=[r for r in factorial if r['split']=='all7']),ensure_ascii=False))
