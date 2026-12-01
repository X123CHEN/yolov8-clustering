"""Summarize completed M02 target and gradient trajectories against T29."""
import csv,json
from pathlib import Path
import numpy as np
from verify_round01_epoch050 import cache,entropy,js,csv_write,jsonl
ROOT=Path(__file__).resolve().parents[1];SUITE=ROOT/'round01_fixed_temperature_100ep_seed11_20261104';P=SUITE/'M02_ema25_r050_fixedT';OUT=SUITE/'checks/M02_final'
v=json.loads((OUT/'verification.json').read_text());ref=Path(v['reference'])
refresh=[];previous=cache(P/'domain_cache/epoch_000.npz');oldref=cache(ref/'domain_cache/epoch_000.npz')
for e in range(25,100,10):
 c=cache(P/f'domain_cache/epoch_{e:03d}.npz');d=cache(ref/f'domain_cache/epoch_{e:03d}.npz')
 refresh.append(dict(epoch=e,entropy=float(entropy(c['soft']).mean()),reference_entropy=float(entropy(d['soft']).mean()),js=float(js(previous['soft'],c['soft']).mean()),reference_js=float(js(oldref['soft'],d['soft']).mean()),hard_change=float(np.mean(c['hard']!=previous['hard'])),reference_hard_change=float(np.mean(d['hard']!=oldref['hard'])),center_shift=float(np.linalg.norm(c['centers']-previous['centers'],axis=1).mean()),cluster0=int((c['hard']==0).sum()),cluster1=int((c['hard']==1).sum())))
 previous,oldref=c,d
csv_write(OUT/'refresh_comparison.csv',refresh)
grad=[]
for name,folder in [('M02',P),('T29',ref)]:
 probes=[g for a in jsonl(folder/'epoch_audit.jsonl') for g in a['gradient_checks']]
 for lo,hi in [(21,25),(26,30),(36,40),(41,50),(51,100)]:
  selected=[g for g in probes if lo<=g['epoch']<=hi]
  grad.append(dict(arm=name,first_epoch=lo,last_epoch=hi,probes=len(selected),ratio_median=float(np.median([g['domain_det_ratio'] for g in selected])),cosine_mean=float(np.mean([g['domain_det_cosine'] for g in selected]))))
csv_write(OUT/'gradient_comparison.csv',grad)
text=['# M02完整结果：固定温度的条件性变化','','M02完成100轮与标准七域9433张评估；最低源验证检测loss选第32轮检测EMA，仅经历第25轮刷新。全部刷新保持T0=111.03002952565828、EMA特征、25/10日程和软目标更新率0.5，初始目标与T29一致。','','| 集合 | T29 AP50/% | M02 AP50/% | 差值/百分点 |','|---|---:|---:|---:|']
for k,label in [('all7','七域'),('source3','源三域'),('target4','未见四域')]:
 val=v['metrics'][k]*100;delta=v['delta_pp'][k];text.append(f'| {label} | {val-delta:.6f} | {val:.6f} | {delta:+.6f} |')
text+=['','七域未达到原始AP≥0.41。相对T29源域改善、未见域下降，不能据七域小幅上升认定普遍泛化收益。与M04相同，方向体现源域/未见域取舍；尚未完成的其他配对结果不用于本次判断。','','## 刷新目标','','| 轮次 | M02熵 | T29熵 | M02 JS | T29 JS | M02标签变化/% | 簇0/簇1 |','|---:|---:|---:|---:|---:|---:|---|']
for row in refresh:text.append(f"| {row['epoch']} | {row['entropy']:.6f} | {row['reference_entropy']:.6f} | {row['js']:.6f} | {row['reference_js']:.6f} | {row['hard_change']*100:.3f} | {row['cluster0']}/{row['cluster1']} |")
text+=['','JS使用自然对数，相对各自上一软目标。簇编号沿用训练对齐。首次刷新后两臂轨迹分化，后续比较是累积训练效应，不能当成相同特征下的离线反事实。','','## 既有梯度','','| 轮次 | M02加权域对抗/检测范数比 | T29范数比 | 倍数 | M02余弦均值 |','|---|---:|---:|---:|---:|']
for a,b in zip(grad[:5],grad[5:]):text.append(f"| {a['first_epoch']}—{a['last_epoch']} | {a['ratio_median']:.6f} | {b['ratio_median']:.6f} | {a['ratio_median']/b['ratio_median']:.3f} | {a['cosine_mean']:.6f} |")
text+=['','采用训练日志中feat3探针，不额外重建历史模型；只分析检测与经过既定权重/GRL的域对抗梯度。固定温度改变了目标和梯度，但未见域没有同步改善，不支持“更尖锐且更强的监督即可改善泛化”。','','## 后续假设','','M04的Student特征、完整目标替换组合在35/45轮发生大幅跳变；M02的EMA特征、0.5目标平滑组合同期稳定。M06相对M04仅换EMA特征，同时与M02形成仅目标更新率不同的辅助对照，区分这两项机制。这个诊断不使用后期跳变解释第31/32轮所选权重，也不预设检测收益。','','[M06计划](../../../round03_ema_full_target_100ep_seed11_20261105/实验计划.md)；[核验记录](verification.json)。']
(OUT/'结论.md').write_text('\n'.join(text)+'\n')
print('\n'.join(text))
