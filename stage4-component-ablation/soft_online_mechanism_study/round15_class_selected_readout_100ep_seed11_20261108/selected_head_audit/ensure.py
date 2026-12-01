"""Complete the preregistered paired-head source audit after formal training."""
from pathlib import Path
import numpy as np

from common import ROOT,read,write,csv_write


def ensure():
    from worker import run,PYTHON
    audit=ROOT/'selected_head_audit';config=read(audit/'diagnosis_config.json')
    output=audit/'selected_best'
    if not (output/'completion.json').exists():
        run('head_student_features',[PYTHON,str(audit/'extract_student_roi.py'),'--anchor','selected_best'],gpu=True)
    extracted=read(output/'completion.json')
    assert extracted['complete'] and extracted['source_only'] and extracted['model_kind']=='paired Student and ROI head'
    if not (audit/'fitted_priors.json').exists():run('head_source_prior',[PYTHON,str(audit/'prepare_prior.py')])
    tracking=output/'head_tracking/completion.json'
    if not tracking.exists():run('head_tracking_diagnosis',[PYTHON,str(audit/'adapt_frozen_head.py'),'--anchor','selected_best'])
    candidate=read(tracking);reference=read(Path(config['control_tracking_reference']))
    assert candidate['complete'] and candidate['source_only'] and candidate['student_updates']==0
    assert candidate['head_epochs']==reference['head_epochs']==20
    rows=[]
    for tag,folder,result in [('C02',Path(config['control_tracking_reference']).parents[1],reference),('C06',output,candidate)]:
        q=np.load(folder/'actual_soft_targets.npy').astype(np.float64)
        index=read(folder/'roi_index.json');counts=np.bincount([r['image_index'] for r in index],minlength=12742)
        test=np.asarray(read(audit/'image_split.json')['test'])
        entropy=float(np.where(counts[test]>0,-(q[test]*np.log(np.maximum(q[test],1e-30))).sum(1),0.).mean())
        rows.append(dict(experiment=tag,selected_epoch=read(folder/'completion.json')['checkpoint_epoch'],
            last_refresh_epoch=read(folder/'completion.json')['last_refresh_epoch'],target_entropy=entropy,
            original_ce=result['original_test_ce'],class_prior_ce=result['class_prior_test_ce'],adapted_ce=result['adapted_test_ce'],
            original_minus_class_prior=result['original_test_ce']-result['class_prior_test_ce'],
            adapted_minus_original=result['adapted_minus_original'],
            adapted_minus_original_ci_low=result['adapted_minus_original_ci'][0],
            adapted_minus_original_ci_high=result['adapted_minus_original_ci'][1],
            adapted_within_class_shuffle_ce_delta=result['adapted_within_class_shuffle_ce_delta']))
    csv_write(audit/'comparison.csv',rows)
    lines=['# C06所选配对Student/ROI头源复核','',
        '每个模型使用自己正式选权对应Student/ROI头与实际软目标，源ROI与图像划分一致。固定Student后，仅在probe-train适应头20轮；表中probe-test图像此前已被检测与原头训练见过，不能解释为未见泛化。','',
        '|实验|选权轮|实际刷新|目标熵|原头CE|类别先验CE|适应后CE|适应减原头95%区间|','|---|---|---|---|---|---|---|---|']
    for r in rows:lines.append('|'+ '|'.join([r['experiment'],str(r['selected_epoch']),str(r['last_refresh_epoch'])]+[f'{r[k]:.6f}' for k in ['target_entropy','original_ce','class_prior_ce','adapted_ce']]+[f"[{r['adapted_minus_original_ci_low']:+.6f},{r['adapted_minus_original_ci_high']:+.6f}]"])+ '|')
    lines+=['','不同模型的表示、所选轮和目标可能不同，绝对CE不直接构成机制优劣；源目标熵、先验差和固定适应余地分别报告。域判别能力或CE改善不能代替检测收益，判断须结合完整训练、源验证轨迹、原梯度和标准评估。该复核不改变正式权重、任何训练参数或FAB。']
    (audit/'诊断结果.md').write_text('\n'.join(lines)+'\n')
    result=dict(complete=True,source_only=True,unseen_used=False,student_updates=0,selected_epoch=extracted['checkpoint_epoch'],
        source_images=12742,source_rois=27475,tracking_epochs=20,head_adaptation_is_diagnostic_only=True,report=str(audit/'诊断结果.md'))
    write(audit/'completion.json',result)
    return result
