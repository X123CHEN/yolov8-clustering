import json,csv
from pathlib import Path
from datetime import datetime
M=Path('/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_mechanism_study')
D=M/'round14_unconditional_head_diagnosis_20261108';D6=M/'round15_class_selected_readout_100ep_seed11_20261108'
C2=M/'round07_roi_condition_control_100ep_seed11_20261107'
read=lambda p:json.loads(p.read_text())
rows=[]
for name,p in [('C01',M/'round10_roi_feature_dependency_diagnosis_20261107/selected_best'),('C02',D/'selected_best')]:
 r=read(p/'head_tracking/completion.json');c=read(p/'completion.json')
 rows.append(dict(experiment=name,selected_epoch=c['checkpoint_epoch'],last_refresh=c['last_refresh_epoch'],original_ce=r['original_test_ce'],class_prior_ce=r['class_prior_test_ce'],adapted_ce=r['adapted_test_ce'],adapted_minus_original=r['adapted_minus_original'],adapted_minus_original_ci=str(r['adapted_minus_original_ci']),within_class_shuffle_ce_delta=r['adapted_within_class_shuffle_ce_delta']))
with (D/'comparison.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
lines=['# C02所选配对Student与ROI域头诊断','',
'以正式源验证选择的第26轮配对Student/ROI头为锚点，实际目标来自第25轮刷新。源训练12742张、有效GT ROI 27475个；固定Student，恢复配对头和Adam状态，仅在固定probe-train适应20轮，固定最终轮评估。','',
'|实验|选权轮|原头CE|类别先验CE|适应后CE|适应减原头的图像bootstrap95%区间|类内置换CE增加|','|---|---|---|---|---|---|---|']
for r in rows:lines.append(f"|{r['experiment']}|{r['selected_epoch']}|{r['original_ce']:.6f}|{r['class_prior_ce']:.6f}|{r['adapted_ce']:.6f}|{r['adapted_minus_original_ci']}|{r['within_class_shuffle_ce_delta']:.6f}|")
lines+=['','C02适应后CE同时低于原头和类别先验，配对图像bootstrap区间均小于0；适应后类内特征置换提高CE。表示中仍有可利用的类内域信息，原头存在适应余地。C01也有这一现象，去掉拼接类别输入没有消除该现象。','',
'两组各自表示、所选轮及实际目标不同，绝对CE不直接构成头优劣的因果对照。Student更新为0，检测权重不变；源图像此前已被检测/原头训练见过，held-out只指此次头适应划分。该结果不构成检测收益，也不用于未见AP调参。','',
'头跟踪频次由既有C04检验，启用时机由既有C05检验；本批不重复这两项训练。C06独立检验类别选择输出层，直接对照C02。']
(D/'诊断结果.md').write_text('\n'.join(lines)+'\n')
(D/'completion.json').write_text(json.dumps(dict(complete=True,source_only=True,unseen_used=False,student_updates=0,source_images=12742,source_rois=27475,tracking_epochs=20,report=str(D/'诊断结果.md')),ensure_ascii=False,indent=2)+'\n')
(D/'commands.json').write_text(json.dumps(dict(extraction=read(D/'launches/selected_student_roi.json'),cpu_commands=['OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /data4/czh/anaconda3/envs/yolo_dg/bin/python -u prepare_prior.py','OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /data4/czh/anaconda3/envs/yolo_dg/bin/python -u adapt_frozen_head.py --anchor selected_best'],analysis_script='/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_mechanism_study/round14_unconditional_head_diagnosis_20261108/report.py'),ensure_ascii=False,indent=2)+'\n')
