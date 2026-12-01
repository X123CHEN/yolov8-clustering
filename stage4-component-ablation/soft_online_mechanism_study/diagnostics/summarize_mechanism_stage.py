"""Collect completed mechanism trials, paired conclusions and reproducible sources."""
import csv,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(p.read_text())
experiments=[('M01','round01_fixed_temperature_100ep_seed11_20261104','M01_student25_r050_fixedT'),('M02','round01_fixed_temperature_100ep_seed11_20261104','M02_ema25_r050_fixedT'),('M03','round01_fixed_temperature_100ep_seed11_20261104','M03_ema20_r050_fixedT'),('M04','round01_fixed_temperature_100ep_seed11_20261104','M04_student25_r100_fixedT'),('M05','round02_center_ema_100ep_seed11_20261105','M05_student25_r100_fixedT_center050'),('M06','round03_ema_full_target_100ep_seed11_20261105','M06_ema25_r100_fixedT'),('M07','round05_center_target050_100ep_seed11_20261105','M07_student25_r050_fixedT_center050')]
eval_sets=[('all7',['Japan','India','United_States','Norway','new_Czech','new_China_Drone','new_China_MotorBike']),('source3',['Japan','India','United_States']),('target4',['Norway','new_Czech','new_China_Drone','new_China_MotorBike'])]
def metrics(folder):
 data={r['domain']:r for r in csv.DictReader((folder/'testing/summary.csv').open())}
 return {split:float(np.mean([float(data[d]['voc_map50']) for d in domains])) for split,domains in eval_sets}
rows=[]
for tag,batch,name in experiments:
 suite=ROOT/batch;p=suite/name;verification=suite/f'checks/{tag}_final/verification.json';v=read(verification);assert v['passed']
 assert read(p/'completion.json')['epochs_completed']==100 and not read(p/'completion.json')['smoke_test']
 done=read(p/'testing/completion.json');assert done['images']==9433 and done['domains_completed']==7 and not done['smoke_test']
 config=read(p/'run_config.json');assert not read(p/'testing/evaluation_config.json')['tta']
 ref=Path(read(p/'experiment_record.json')['reference']);a,b=metrics(p),metrics(ref)
 for split in a:assert np.isclose(a[split],v['metrics'][split],rtol=0,atol=1e-12)
 best=read(p/'best_checkpoint.json')['epoch'];warm=config['warmup_epochs'];refreshes=list(range(warm,100,config['refresh_interval']))
 row=dict(experiment=tag,full_name=name,reference=ref.name.split('_')[0],epochs=100,selected_epoch=best,selected_refreshes=','.join(str(e) for e in refreshes if e<best),feature_model=config['online_feature_model'],temperature_mode=config['temperature_mode'],temperature=config['temperature'],center_rate=config.get('center_update_rate',1.),target_rate=config['online_target_update_rate'])
 row.update({split+'_voc_map50':a[split] for split in a});row.update({split+'_delta_pp':100*(a[split]-b[split]) for split in a})
 row.update(goal_reached=a['all7']>=.41,folder=str(p),snapshot=str(suite/'source_snapshot'),weights=str(p/'best_epoch_weights.pth'),config=str(p/'run_config.json'),evaluation=str(p/'testing/evaluation_config.json'),verification=str(verification));rows.append(row)
with (ROOT/'阶段汇总.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
text=['# 潜在域机制阶段总结','','M01—M07全部完成100轮、seed11、既定源验证检测loss选检测EMA和标准单视图七域9433张评估，核验通过。七组所选权重均只经历首次刷新。单视图最高M04为40.872453%，仍低于既有Soft Fixed T02的40.958326%，原单视图AP≥0.41目标尚未达到。','','## 标准单视图完整结果','','AP50为百分数，差值为相对各自单变量直接对照的百分点。','','| 实验 | 直接对照 | 所选轮 | 经历刷新 | 七域 | 源三域 | 未见四域 | 七域差 |','|---|---|---:|---|---:|---:|---:|---:|']
for r in rows:text.append(f"| {r['experiment']} | {r['reference']} | {r['selected_epoch']} | {r['selected_refreshes']} | {100*r['all7_voc_map50']:.6f} | {100*r['source3_voc_map50']:.6f} | {100*r['target4_voc_map50']:.6f} | {r['all7_delta_pp']:+.6f} |")
text+=['','## 完成的机制判读','','| 机制 | 事实 | 结论边界 |','|---|---|---|','| 固定实际温度 | 首次目标更尖锐、JS更大，已有梯度改变；四组七域两升两降 | 不支持关闭温度重标定即可普遍改善检测；停止温度细扫 |','| 中心平滑 | M05/M04减弱部分后期跳变，首次变化增大；M07/M01的前几次变化也增大 | 两种目标率下七域均未改善；不支持预设中心与目标平滑叠加有益 |','| 检测EMA聚类特征 | M06在35—95轮标签变化均≤1.860%，完整目标替换仍稳定 | 稳定性作用成立，但七域低于M04/M02；不能用后期轨迹解释早期best |','| 源训练重新标准化 | best硬归属变化约1.5%—1.7%，国家与D20出现关联同时下降 | 只有几何敏感性证据，没有明确优势支持检测训练 |','| GMM/相邻层特征 | GMM后验过尖，feat1+feat2未显示明确综合优势 | 不进入对应检测训练 |','| 同模型温度梯度 | M01范数接近，M04固定目标的梯度约为反事实0.84倍、方向改变 | 低熵不保证更强即时梯度；第100轮诊断不能重建另一训练轨迹 |',
'','## 中心与目标平滑的完整配对','','| 实验 | 中心率 | 目标率 | 七域AP50/% | 源三域/% | 未见四域/% |','|---|---:|---:|---:|---:|---:|']
by={r['experiment']:r for r in rows}
for tag in ['M04','M05','M01','M07']:
 r=by[tag];text.append(f"| {tag} | {r['center_rate']} | {r['target_rate']} | {100*r['all7_voc_map50']:.6f} | {100*r['source3_voc_map50']:.6f} | {100*r['target4_voc_map50']:.6f} |")
text+=['','中心0.5在目标率1时相对M04下降0.203073个百分点，在目标率0.5时相对M01下降0.045243个百分点。方向均未改善七域，源域和未见域的取舍依赖配置；不把单seed微小差异视为稳定交互结论。',
'','## 六视图TTA独立结果','','用户确认的512/640/768×正常/水平翻转、候选合并后统一类别NMS已在GPU0完成。原best权重与七域图像列表保持一致，三组在该新增推理协议下均达到七域AP≥0.41：','','| 模型 | 无TTA/% | 六视图TTA/% | 提升/百分点 |','|---|---:|---:|---:|','| T02 Soft Fixed | 40.958326 | 41.968756 | +1.010430 |','| T25 Hard Online | 40.592598 | 41.844895 | +1.252297 |','| T19 Soft Online | 40.856744 | 41.790677 | +0.933934 |',
'','TTA增加推理计算，原单视图训练比较保留；不以TTA达标替代单视图目标或宣称聚类机制单独改善。逐域与COCO指标见[TTA完整结果](tta_best3_multiscale_flip_20261105/测试结果.md)。',
'','## 执行决定','','本轮预定训练和离线诊断均已完成，未发现已有接续任务。当前没有证据支持继续扩大温度、对抗权重、中心率、目标率或特征组合，不追加GPU训练或重复诊断。授权GPU0/1/6/7在最后检查时均空闲，保留给有独立依据的后续任务，不抢占其他用户。FAB保持原实现和配置。',
'','## 复现索引','','[阶段汇总CSV](阶段汇总.csv)包含每组完整目录、冻结代码、权重、实际配置、评估配置和最终核验路径；[运行与复现](reproduction.md)记录脚本与协议。原始训练、预测和权重全部保留。','','| 结果 | 完整结论与核验目录 |','|---|---|','| M01—M04固定温度 | [最终报告](round01_fixed_temperature_100ep_seed11_20261104/checks/final/完整结论.md) |','| M05中心平滑 | [最终报告](round02_center_ema_100ep_seed11_20261105/checks/M05_final/完整结论.md) |','| M06检测EMA特征 | [最终报告](round03_ema_full_target_100ep_seed11_20261105/checks/M06_final/完整结论.md) |','| M07中心与目标平滑 | [最终报告](round05_center_target050_100ep_seed11_20261105/checks/M07_final/完整结论.md) |','| 标准化敏感性 | [诊断](round04_scaler_diagnosis_20261105/diagnosis_report.md) |','| 同模型梯度 | [诊断](round06_paired_gradient_diagnosis_20261105/diagnosis_report.md) |',
'','## 限制','','单seed探索且七域反复用于调参，微小AP差异不代表跨seed稳定收益；历史刷新前后Student/EMA快照缺失，配置、执行路径和可用缓存用于核验，不能重建缺失轨迹。各组所选权重均只经历首次刷新，后期稳定性与早期所选检测模型效果分开解释。']
(ROOT/'机制阶段总结.md').write_text('\n'.join(text)+'\n');print('\n'.join(text[:text.index('## 完成的机制判读')]))
