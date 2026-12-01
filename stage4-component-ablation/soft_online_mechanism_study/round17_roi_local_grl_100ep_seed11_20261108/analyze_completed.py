"""C07 full-protocol verification and paired source probe comparison."""
import csv
from pathlib import Path
import numpy as np
from common import ROOT,read,write,csv_write


def recall(cm):return np.diag(cm)/np.maximum(cm.sum(1),1)


def main():
    ref=read(ROOT/'study_reference.json');study=Path(ref['C01_study']);folder=ROOT/ref['name'];c01=Path(ref['direct_control_run'])
    assert read(ROOT/'final_verification.json')['passed']
    cfg=read(folder/'run_config.json');metrics=list(csv.DictReader((folder/'metrics/metrics_epoch.csv').open()));best=read(folder/'best_checkpoint.json')
    assert len(metrics)==100 and read(folder/'completion.json')['epochs_completed']==100
    assert cfg['seed']==11 and cfg['total_batch_size']==12 and cfg['input_shape']==[640,640]
    assert int(min(metrics,key=lambda r:float(r['val_loss']))['epoch'])==best['epoch']==28
    assert 'GT onehot' in cfg['conditional_head'] and cfg['conditional_feature_warmup_epochs']==25 and cfg['conditional_grl_schedule']=='dann_gamma10_since_roi_activation_remaining_steps'
    evaluation=read(folder/'testing/completion.json');ec=read(folder/'testing/evaluation_config.json')
    assert evaluation['images']==9433 and evaluation['domains_completed']==7 and not ec['tta']
    assert ec['weights']==str(folder/'best_epoch_weights.pth')
    per=list(csv.DictReader((folder/'testing/summary.csv').open()));assert len(per)==7 and sum(int(r['images']) for r in per)==9433
    means=list(csv.DictReader((ROOT/'comparison.csv').open()));candidate=next(r for r in means if r['experiment']=='C07');control=next(r for r in means if r['experiment']=='C05')
    for split,items in [('all7',per),('source3',[r for r in per if r['domain'] in ['Japan','India','United_States']]),('target4',[r for r in per if r['domain'] not in ['Japan','India','United_States']])]:
        assert np.isclose(float(candidate[split+'_voc_map50']),np.mean([float(r['voc_map50']) for r in items]),atol=1e-14)
    rows=[]
    for layer in [2,3]:
        for probe,classes in [('roi_category',4),('roi_initial_domain',2),('image_initial_domain',2)]:
            name=f'feat{layer}_{probe}_test_predictions.npz'
            with np.load(Path(ref['direct_control_root'])/'results/probes/C05'/name) as a,np.load(ROOT/'results/probes/C07'/name) as b:
                truth=a['truth'].copy();old=a['prediction'].copy();new=b['prediction'].copy();ids=a['image_index'].copy()
                assert np.array_equal(truth,b['truth']) and np.array_equal(ids,b['image_index'])
            unique,inverse=np.unique(ids,return_inverse=True);old_cm=np.zeros((len(unique),classes*classes),dtype=np.int64);new_cm=old_cm.copy()
            np.add.at(old_cm,(inverse,truth*classes+old),1);np.add.at(new_cm,(inverse,truth*classes+new),1)
            before=recall(old_cm.sum(0).reshape(classes,classes));after=recall(new_cm.sum(0).reshape(classes,classes))
            rng=np.random.default_rng(11);boot=[]
            for _ in range(200):
                weights=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)))
                delta=recall((weights@new_cm).reshape(classes,classes))-recall((weights@old_cm).reshape(classes,classes))
                boot.append(np.r_[delta.mean(),delta])
            low,high=np.quantile(boot,[.025,.975],axis=0);before=np.r_[before.mean(),before];after=np.r_[after.mean(),after]
            names=['balanced_accuracy']+(['D00','D10','D20','D40'] if classes==4 else ['cluster0_recall','cluster1_recall'])
            for i,metric in enumerate(names):rows.append(dict(layer=layer,probe=probe,metric=metric,C05=float(before[i]),C07=float(after[i]),delta=float(after[i]-before[i]),delta_ci_low=float(low[i]),delta_ci_high=float(high[i]),samples=len(truth),images=len(unique),bootstrap_repeats=200,seed=11))
    csv_write(ROOT/'paired_source_probe_comparison.csv',rows)
    effects={split:100*(float(candidate[split+'_voc_map50'])-float(control[split+'_voc_map50'])) for split in ['all7','source3','target4']}
    category=[r for r in rows if r['probe']=='roi_category' and r['metric']=='balanced_accuracy']
    import json
    gradients=[];trajectory=[]
    for tag,path in [('C05',c01),('C07',folder)]:
        audits=[json.loads(line) for line in (path/'epoch_audit.jsonl').read_text().splitlines()];assert len(audits)==100
        for row,a in zip(csv.DictReader((path/'metrics/metrics_epoch.csv').open()),audits):
            trajectory.append(dict(experiment=tag,epoch=int(row['epoch']),source_val_loss=float(row['val_loss']),roi_loss=a['conditional_loss'],roi_detached=a['conditional_input_detached']))
        for label,lo,hi in [('before_onset',1,25),('onset026_029',26,29),('after_refresh025',26,35),('matched_prefix028',1,28),('full100',1,100)]:
            group=[g for a in audits[lo-1:hi] for g in a['gradient_checks'] if g['grl_coeff']>0 and g['detection']>0]
            for branch,key in [('domain','domain_det_cosine'),('conditional','conditional_detection_cosine')]:
                g=[r for r in group if r[branch]>0 and key in r]
                gradients.append(dict(experiment=tag,window=label,branch=branch,probes=len(g),weighted_ratio_median=float(np.median([r[branch]/r['detection'] for r in g])) if g else 0.,cosine_median=float(np.median([r[key] for r in g])) if g else None))
    csv_write(ROOT/'full_source_gradient_comparison.csv',gradients);csv_write(ROOT/'full_source_validation.csv',trajectory)
    head=read(ROOT/'selected_head_audit/selected_best/head_tracking/completion.json')
    lines=['# C07完整结论与接续依据','',f"C07完成100轮seed11，最低源验证检测loss选28轮检测EMA，loss={best['val_loss']:.9f}；标准单视图七域9433张、源EMA探针及所选配对Student/头复核核验通过。只经历25轮刷新，ROI反馈经历26—28轮。",'',
        '|实验|七域AP50/%|源三域/%|未见四域/%|','|---|---|---|---|']
    for r in means:lines.append('|'+r['experiment']+'|'+ '|'.join(f"{100*float(r[k+'_voc_map50']):.6f}" for k in ['all7','source3','target4'])+'|')
    lines+=['',f"C07相对C05分别{effects['all7']:+.6f}/{effects['source3']:+.6f}/{effects['target4']:+.6f}pp，未超过M04/T02，未达0.41。源/未见存在取舍，不能把单seed小幅改善写成稳定收益。",'',
        '|层|类别探针BA差/百分点|配对图像bootstrap95%区间/百分点|','|---|---|---|']
    for r in category:lines.append(f"|{r['layer']}|{100*r['delta']:+.6f}|[{100*r['delta_ci_low']:+.6f},{100*r['delta_ci_high']:+.6f}]|")
    lines+=['','200次描述性配对图像bootstrap，未作多重比较校正；检测器已见源训练图像，held-out仅指探针划分。','',
        f"所选配对头原CE={head['original_test_ce']:.6f}，类别先验={head['class_prior_test_ce']:.6f}，固定Student适应20轮后={head['adapted_test_ce']:.6f}，适应减原头95%区间={head['adapted_minus_original_ci']}。C05原头CE0.809366、同目标类别先验0.668289、适应后0.470858；C07原头已低于先验且适应余地较小，但两组best在28/29轮、表示不同，不能直接当成同轮次同步改善的因果证据。",'',
        '已有全轨迹梯度、源验证与刷新产物保存。ROI启用首步系数0、原图像系数0.848284，局部/全局DANN公式分别核验；域梯度强度或CE改善不替代检测收益，35轮及之后反馈不解释28轮检测权重。','',
        '## 下一步','',
        '按已登记C07后续实验安排接续两项独立源诊断：round18同35轮C05/C07配对Student/头复核，先核验25轮状态/目标后复用F25缓存；round19冻结T02/M04编码器的全图/GT框并集前景/背景补集描述对照。独立提取并行使用授权空闲GPU，已有best缓存和旧源码/权重不覆盖。新训练方向与参数只由源证据决定，不扩GRL斜率/时长网格；本次未预设C08配置。FAB原实现保持。']
    (ROOT/'完整结论.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion_analysis.json',dict(complete=True,epochs=100,selected_epoch=28,selected_refreshes=[25],selected_roi_feedback_epochs=[26,28],images=9433,direct_control='C05',ap_delta_percentage_points=effects,source_paired_probe_bootstrap=200,new_gpu_jobs_for_completion_analysis=0,unseen_ap_used_for_training_decision=False,success=False,next_mechanism='Preregistered D18 matched035 and D19 foreground/background source diagnoses; no GRL grid or premature C08'))
    print('C07_COMPLETION_ANALYZED',category,effects,flush=True)


if __name__=='__main__':main()
