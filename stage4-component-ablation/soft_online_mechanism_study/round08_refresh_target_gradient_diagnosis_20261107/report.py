"""Aggregate the paired source target intervention without inferring training causality."""
import csv,json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
rows=[];batches=[]
for epoch in [25,35]:
 D=R/f'refresh_{epoch:03d}';done=json.loads((D/'completion.json').read_text())
 assert done['complete'] and done['images']==96 and done['batches']==8 and done['optimizer_updates']==0
 assert done['feature_leaf_verified_against_full_input_graph'] and done['gradient_linearity_verified']
 data=list(csv.DictReader((D/'paired_gradients.csv').open()));assert len(data)==48
 batches.append(json.loads((D/'source_batches.json').read_text()))
 for component in ['image_domain','conditional_roi','combined_domain']:
  for version in ['before','after']:
   group=[r for r in data if r['component']==component and r['version']==version]
   assert len(group)==8,(component,version)
   values=lambda k:np.asarray([float(r[k]) for r in group])
   rows.append(dict(refresh_epoch=epoch,component=component,version=version,
    weighted_ce_mean=float(np.mean(values('weighted_ce'))),
    norm_ratio_median=float(np.median(values('domain_detection_norm_ratio'))),
    detection_cosine_median=float(np.median(values('domain_detection_cosine'))),
    detection_cosine_negative_fraction=float(np.mean(values('domain_detection_cosine')<0)),
    before_after_gradient_cosine_median=float(np.median(values('before_after_gradient_cosine')))))
assert [b['image_indices'] for b in batches[0]]==[b['image_indices'] for b in batches[1]]
with (R/'summary.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
lines=['# 刷新前后同模型目标梯度诊断','','C01第25和35轮边界各固定96张源图像、8批次、193个ROI；同一Student/图像头/ROI头、同前向logits，仅切换刷新前后软目标。eval、无增强、无参数更新，实际边界GRL及原固定损失强度。feat3叶节点梯度已与完整图梯度比较一致。', '', '|刷新|分支|目标|域/检测梯度范数批中位数|检测余弦批中位数|负余弦批比例|刷新前后域梯度余弦批中位数|','|---|---|---|---|---|---|---|']
for r in rows:lines.append('|'+ '|'.join([str(r['refresh_epoch']),r['component'],r['version']]+[f'{r[k]:.6f}' for k in ['norm_ratio_median','detection_cosine_median','detection_cosine_negative_fraction','before_after_gradient_cosine_median']])+'|')
lines+=['','第25轮是C01所选27轮权重之前的首次刷新，具有时间上的相关性。第35轮晚于所选权重，仅说明后期即时敏感性；不能解释27轮best。','',
'目标刷新会改变域梯度方向及相对强度；表中数值描述固定源样本上的即时响应，不等于训练反馈或检测收益。图像和ROI分支共同换目标，尚不能由本诊断孤立归因ROI目标。C03固定ROI初始目标、保持图像Online，可独立检验这一探索性假设；C02类别输入消融检验另一因素。','',
'未见域未参与诊断，未调整既有训练。原始逐批CSV、样本索引和两个目标缓存/状态路径保留。']
(R/'诊断结果.md').write_text('\n'.join(lines)+'\n')
(R/'completion.json').write_text(json.dumps(dict(complete=True,refresh_epochs=[25,35],source_images_per_boundary=96,batches_per_boundary=8,paired_targets_only=True,training_updates=0,summary=str(R/'summary.csv')),indent=2)+'\n')
print('\n'.join(lines))
