"""Summarize completed M01 target and gradient trajectories against T19."""
import csv,json
from pathlib import Path
import numpy as np
from verify_round01_epoch050 import cache,entropy,js,csv_write,jsonl
ROOT=Path(__file__).resolve().parents[1];SUITE=ROOT/'round01_fixed_temperature_100ep_seed11_20261104';P=SUITE/'M01_student25_r050_fixedT';OUT=SUITE/'checks/M01_final'
v=json.loads((OUT/'verification.json').read_text());ref=Path(v['reference'])
refresh=[];previous=cache(P/'domain_cache/epoch_000.npz');oldref=cache(ref/'domain_cache/epoch_000.npz')
for e in range(25,100,10):
 c=cache(P/f'domain_cache/epoch_{e:03d}.npz');d=cache(ref/f'domain_cache/epoch_{e:03d}.npz')
 refresh.append(dict(epoch=e,entropy=float(entropy(c['soft']).mean()),reference_entropy=float(entropy(d['soft']).mean()),js=float(js(previous['soft'],c['soft']).mean()),reference_js=float(js(oldref['soft'],d['soft']).mean()),hard_change=float(np.mean(c['hard']!=previous['hard'])),reference_hard_change=float(np.mean(d['hard']!=oldref['hard'])),center_shift=float(np.linalg.norm(c['centers']-previous['centers'],axis=1).mean()),cluster0=int((c['hard']==0).sum()),cluster1=int((c['hard']==1).sum())))
 previous,oldref=c,d
csv_write(OUT/'refresh_comparison.csv',refresh)
grad=[]
for name,folder in [('M01',P),('T19',ref)]:
 probes=[g for a in jsonl(folder/'epoch_audit.jsonl') for g in a['gradient_checks']]
 for lo,hi in [(21,25),(26,30),(36,40),(41,50),(51,100)]:
  selected=[g for g in probes if lo<=g['epoch']<=hi]
  grad.append(dict(arm=name,first_epoch=lo,last_epoch=hi,probes=len(selected),ratio_median=float(np.median([g['domain_det_ratio'] for g in selected])),cosine_mean=float(np.mean([g['domain_det_cosine'] for g in selected]))))
csv_write(OUT/'gradient_comparison.csv',grad)
text=['# M01完整结果：固定温度的条件性变化','','M01完成100轮与标准七域9433张评估；最低源验证检测loss选第27轮检测EMA，仅经历第25轮刷新。全部刷新保持T0=111.03002952565828、Student特征、25/10日程和软目标更新率0.5，初始目标与T19一致。','','| 集合 | T19 AP50/% | M01 AP50/% | 差值/百分点 |','|---|---:|---:|---:|']
for k,label in [('all7','七域'),('source3','源三域'),('target4','未见四域')]:
 val=v['metrics'][k]*100;delta=v['delta_pp'][k];text.append(f'| {label} | {val-delta:.6f} | {val:.6f} | {delta:+.6f} |')
text+=['','七域未达到原始AP≥0.41。相对T19七域及源域下降、未见域小幅上升。固定温度改变监督但未改善该组七域结果，不支持它在Student、目标更新率0.5条件下足以改善既定检测目标。M02/M04方向相反，收益有配置依赖，不能细扫温度追逐七域结果。','','## 刷新目标','','| 轮次 | M01熵 | T19熵 | M01 JS | T19 JS | M01标签变化/% | 簇0/簇1 |','|---:|---:|---:|---:|---:|---:|---|']
for row in refresh:text.append(f"| {row['epoch']} | {row['entropy']:.6f} | {row['reference_entropy']:.6f} | {row['js']:.6f} | {row['reference_js']:.6f} | {row['hard_change']*100:.3f} | {row['cluster0']}/{row['cluster1']} |")
text+=['','JS使用自然对数，相对各自上一软目标。簇编号沿用训练对齐。首次刷新后两臂轨迹分化，后续比较是累积训练效应，不能当成相同特征下的离线反事实。','','## 既有梯度','','| 轮次 | M01加权域对抗/检测范数比 | T19范数比 | 倍数 | M01余弦均值 |','|---|---:|---:|---:|---:|']
for a,b in zip(grad[:5],grad[5:]):text.append(f"| {a['first_epoch']}—{a['last_epoch']} | {a['ratio_median']:.6f} | {b['ratio_median']:.6f} | {a['ratio_median']/b['ratio_median']:.3f} | {a['cosine_mean']:.6f} |")
text+=['','采用训练日志中feat3探针，只分析检测与经过既定权重/GRL的域对抗梯度。固定温度使监督更尖锐且改变了梯度，但该组七域下降；更强监督不能直接等同于检测收益。','','## 完成配对及后续诊断','','M01与M04仅软目标更新率不同；35/45轮M01标签变化约3.26%/2.68%，M04约43.89%/43.88%。在该Student配置中，0.5目标平滑与后期轨迹稳定相伴，但M01七域比M04低0.256029个百分点。两组所选27/31轮均只经历首次刷新，后期稳定性不能用来解释此前所选权重。','','中心平滑M05与EMA特征M06正在独立检验。GPU0接续M01/M04已完成模型的源训练特征与标准化敏感性诊断，以同一特征隔离S0与当前源训练标准化的几何作用；不增加没有证据的新训练组合。该离线诊断不重建历史Student，检测改善仍是假设。','','[诊断计划](../../../round04_scaler_diagnosis_20261105/实验计划.md)；[核验记录](verification.json)。']
(OUT/'结论.md').write_text('\n'.join(text)+'\n')
print('\n'.join(text))
