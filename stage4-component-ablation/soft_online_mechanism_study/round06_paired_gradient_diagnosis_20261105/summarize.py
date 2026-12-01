"""Summarize paired gradient measurements without inferring detection gains."""
import csv,json
from pathlib import Path
import numpy as np
S=Path(__file__).resolve().parent
rows=[];targets=[]
for tag in ['M01','M04']:
 p=S/'results'/tag;meta=json.loads((p/'completion.json').read_text());assert meta['complete']
 targets.append(meta);data=list(csv.DictReader((p/'gradients.csv').open()));assert len(data)==192
 for layer in ['feat1_80x80','feat2_40x40','feat3_20x20']:
  v=[x for x in data if x['layer']==layer]
  row=dict(experiment=tag,layer=layer,batches=len(v))
  for key in ['actual_ratio','counter_ratio','actual_detection_cosine','counter_detection_cosine','domain_pair_cosine','relative_gradient_difference']:
   row[key+'_median']=float(np.median([float(x[key]) for x in v]))
  row['ratio_of_medians']=row['actual_ratio_median']/row['counter_ratio_median'];rows.append(row)
with (S/'summary.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
text=['# 同模型温度目标梯度诊断','','每个batch共享模型及判别器前向，仅最后95轮刷新目标的温度不同。保持真实85轮旧目标及原目标更新率。模型是第100轮Student及匹配判别器，以下结果不等同于重新训练收益。','','| 实验 | 固定T | 反事实T | 实际熵 | 反事实熵 | 目标JS |','|---|---:|---:|---:|---:|---:|']
for x in targets:text.append(f"| {x['experiment']} | {x['fixed_temperature']:.4f} | {x['counter_temperature']:.4f} | {x['actual_entropy']:.6f} | {x['counter_entropy']:.6f} | {x['target_js']:.6f} |")
text+=['','| 实验 | 层 | 固定目标域/检测范数比 | 反事实范数比 | 比值 | 两域梯度余弦 | 相对梯度差 |','|---|---|---:|---:|---:|---:|---:|']
for x in rows:text.append(f"| {x['experiment']} | {x['layer']} | {x['actual_ratio_median']:.6f} | {x['counter_ratio_median']:.6f} | {x['ratio_of_medians']:.3f} | {x['domain_pair_cosine_median']:.6f} | {x['relative_gradient_difference_median']:.4f} |")
text+=['','各值取64个相同源训练batch的中位数，域梯度已乘既定对抗权重并经过GRL。仅在内存中前向/求梯度，无优化器更新，不修改保存权重。','','此诊断隔离给定最终模型的即时目标效应。跨训练轨迹的表征、判别器、样本与BN状态均可能不同，不能用两个结果简单相减量化训练反馈。不能据第100轮诊断解释早期所选EMA或推断未见域检测收益。']
(S/'诊断结果.md').write_text('\n'.join(text)+'\n')
(S/'completion.json').write_text(json.dumps(dict(complete=True,experiments=['M01','M04'],batches_per_experiment=64,layers=3,optimizer_updates=0),indent=2)+'\n')
