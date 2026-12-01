"""Aggregate completed source-only epoch050 outputs in this batch directory."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,csv
import numpy as np

R=Path(__file__).resolve().parent;M=R.parent;S=M/'semantic_conditional_study_20261106'
read=lambda p:json.loads(p.read_text())
def write(p,o):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csv_write(p,rows):
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

data={tag:read(R/tag/'analysis.json') for tag in ['C01','C02','C03','C04']}
assert all(read(R/tag/'completion.json')['complete'] for tag in data)
batches={'C02':'round07_roi_condition_control_100ep_seed11_20261107','C03':'round09_fixed_roi_target_100ep_seed11_20261107','C04':'round11_roi_head_tracking_100ep_seed11_20261107'}
runs={tag:M/batch/read(M/batch/'study_reference.json')['name'] for tag,batch in batches.items()}
with np.load(S/'model_validation/C01_online_class_conditional/domain_cache/epoch_025.npz') as a,np.load(runs['C03']/'domain_cache/epoch_025.npz') as b:
 c03_first_refresh_equal=all(np.array_equal(a[k],b[k]) for k in ['centers','hard','soft','distances'])
assert c03_first_refresh_equal
with np.load(runs['C03']/'domain_cache/epoch_000.npz') as cache:
 q=cache['soft'];initial_roi_entropy=float(-(q*np.log(np.maximum(q,1e-30))).sum(1).mean())
base=data['C01']['prefix_source_validation_min_loss'];summary=[]
for tag,d in data.items():
 row=dict(experiment=tag,prefix_best_epoch=d['prefix_source_validation_min_epoch'],prefix_best_source_loss=d['prefix_source_validation_min_loss'],source_loss_delta_C01=d['prefix_source_validation_min_loss']-base,selected_refreshes=d['prefix_selected_refreshes'],pre_refresh_roi_detection_norm_median=next(g['weighted_domain_detection_norm_median'] for g in d['gradients'] if g['window']=='before_first_refresh' and g['loss']=='conditional'),late_roi_detection_norm_median=next(g['weighted_domain_detection_norm_median'] for g in d['gradients'] if g['window']=='after_refresh045' and g['loss']=='conditional'),extra_roi_head_steps=sum(r['conditional_pre_updates'] for r in d['source_trajectory']))
 summary.append(row)
csv_write(R/'node_summary.csv',summary)
csv_write(R/'all_refresh_comparison.csv',[r for d in data.values() for r in d['refreshes']])
csv_write(R/'all_gradient_comparison.csv',[r for d in data.values() for r in d['gradients']])
lines=['# C02/C03/C04前50轮节点汇总','',
 '三组源协议核验均通过，保持原100轮。固定实际T0=111.03002952565828、Student25/10、目标率1、图像权重0.029158658325890714、ROI权重0.22017749279966878及FAB0.3保持。C02常零条件、C03固定ROI/动态图像目标、C04预优化计数分别核验。未读取当前best权重或测试AP，未修改训练。','',
 '|实验|前50轮源loss最低轮|最低源验证检测loss|相对C01差值|该位置经历刷新|','|---|---|---|---|---|']
for r in summary:lines.append(f"|{r['experiment']}|{r['prefix_best_epoch']}|{r['prefix_best_source_loss']:.8f}|{r['source_loss_delta_C01']:+.8f}|{r['selected_refreshes']}|")
lines+=['','## 目标、刷新与梯度','',
 f'C03首次25轮刷新缓存与C01的中心、软硬目标和距离逐项完全一致；其后ROI保持初始目标，图像Online继续更新。固定ROI目标平均熵为{initial_roi_entropy:.6f}，图像目标熵在25/35/45轮分别为'+ '/'.join(f"{r['mean_entropy']:.6f}" for r in data['C03']['refreshes'])+'。这核实目标来源分离，不证明固定ROI目标有检测收益。','',
 'C04前50轮额外优化ROI头53,100步；45轮完整快照中的头Adam计数满足每个有目标batch两次更新。第46—50轮预优化前/后平均ROI CE分别为'+f"{np.mean([r['conditional_pre_loss'] for r in data['C04']['source_trajectory'][45:50]]):.8f}/"+f"{np.mean([r['conditional_loss'] for r in data['C04']['source_trajectory'][45:50]]):.8f}"+'，平均单步CE下降可观测，但不能等同检测收益。','',
 '|实验|1—25轮加权ROI/检测梯度范数中位比|46—50轮中位比|','|---|---|---|']
for r in summary:lines.append(f"|{r['experiment']}|{100*r['pre_refresh_roi_detection_norm_median']:.4f}%|{100*r['late_roi_detection_norm_median']:.4f}%|")
lines+=['',
 'C04早期相对ROI梯度更强，后期范数中位比与C01接近；不能宣称头预优化在全程都增强同一强度。各组所汇总中位比均较小，余弦接近零且正负混合，既不能据范数排除方向问题，也不能宣称类别保护。完整窗口、计数和余弦见all_gradient_comparison.csv。','',
 'C04在35/45轮的目标JS为0.008024/0.005814，高于C01的0.002312/0.001128；C02为0.005270/0.002147，C03为0.003128/0.001795。这是不同训练反馈下的更新幅度，不能把更稳定或更大漂移直接解释为检测优劣。完整熵、标签比例和中心位移见all_refresh_comparison.csv。','',
 '## 阶段判断与接续','',
 '前50轮没有明确源验证loss改善：C03与C01基本持平，C02/C04略高；小差异仅属当前seed的阶段观察。四组最低源loss位置均只经历25轮首次刷新，35/45轮轨迹不解释更早位置。这里没有标准七域新结果，不据此判定任何组的最终检测收益或41%目标。','',
 'C02/C03/C04继续既定100轮、最低源验证检测loss选检测EMA和标准单视图七域9433张。C04完成后执行已接入的配对Student/ROI头跟踪复核。待100轮完成事件再分析并依据源证据接续；持续Goal保持暂停，仅由节点/真实故障事件触发，不新增候选、监控器或GPU作业。']
(R/'节点汇总.md').write_text('\n'.join(lines)+'\n')

print(R/'节点汇总.md')
