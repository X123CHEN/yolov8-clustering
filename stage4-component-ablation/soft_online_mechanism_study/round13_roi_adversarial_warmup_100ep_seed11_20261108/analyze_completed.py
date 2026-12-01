"""C05 full-protocol verification and paired source probe comparison."""
import csv
from pathlib import Path
import numpy as np
from common import ROOT,read,write,csv_write


def recall(cm):return np.diag(cm)/np.maximum(cm.sum(1),1)


def main():
    ref=read(ROOT/'study_reference.json');study=Path(ref['C01_study']);folder=ROOT/ref['name'];c01=Path(ref['C01_run'])
    assert read(ROOT/'final_verification.json')['passed']
    cfg=read(folder/'run_config.json');metrics=list(csv.DictReader((folder/'metrics/metrics_epoch.csv').open()));best=read(folder/'best_checkpoint.json')
    assert len(metrics)==100 and read(folder/'completion.json')['epochs_completed']==100
    assert cfg['seed']==11 and cfg['total_batch_size']==12 and cfg['input_shape']==[640,640]
    assert int(min(metrics,key=lambda r:float(r['val_loss']))['epoch'])==best['epoch']==29
    assert 'GT onehot' in cfg['conditional_head'] and cfg['conditional_feature_warmup_epochs']==25
    evaluation=read(folder/'testing/completion.json');ec=read(folder/'testing/evaluation_config.json')
    assert evaluation['images']==9433 and evaluation['domains_completed']==7 and not ec['tta']
    assert ec['weights']==str(folder/'best_epoch_weights.pth')
    per=list(csv.DictReader((folder/'testing/summary.csv').open()));assert len(per)==7 and sum(int(r['images']) for r in per)==9433
    means=list(csv.DictReader((ROOT/'comparison.csv').open()));candidate=next(r for r in means if r['experiment']=='C05');control=next(r for r in means if r['experiment']=='C01')
    for split,items in [('all7',per),('source3',[r for r in per if r['domain'] in ['Japan','India','United_States']]),('target4',[r for r in per if r['domain'] not in ['Japan','India','United_States']])]:
        assert np.isclose(float(candidate[split+'_voc_map50']),np.mean([float(r['voc_map50']) for r in items]),atol=1e-14)
    rows=[]
    for layer in [2,3]:
        for probe,classes in [('roi_category',4),('roi_initial_domain',2),('image_initial_domain',2)]:
            name=f'feat{layer}_{probe}_test_predictions.npz'
            with np.load(study/'results/probes/C01'/name) as a,np.load(ROOT/'results/probes/C05'/name) as b:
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
            for i,metric in enumerate(names):rows.append(dict(layer=layer,probe=probe,metric=metric,C01=float(before[i]),C05=float(after[i]),delta=float(after[i]-before[i]),delta_ci_low=float(low[i]),delta_ci_high=float(high[i]),samples=len(truth),images=len(unique),bootstrap_repeats=200,seed=11))
    csv_write(ROOT/'paired_source_probe_comparison.csv',rows)
    effects={split:100*(float(candidate[split+'_voc_map50'])-float(control[split+'_voc_map50'])) for split in ['all7','source3','target4']}
    category=[r for r in rows if r['probe']=='roi_category' and r['metric']=='balanced_accuracy']
    import json
    gradients=[];source_rows=[]
    for tag,path in [('C01',c01),('C05',folder)]:
        audits=[json.loads(line) for line in (path/'epoch_audit.jsonl').read_text().splitlines()]
        assert len(audits)==100
        if tag=='C05':
            assert all(r['conditional_input_detached']==(r['epoch']<=25) for r in audits)
            assert all(g['conditional']==0 for r in audits[:25] for g in r['gradient_checks'])
            assert all(g['conditional']>0 for r in audits[25:] for g in r['gradient_checks'])
        selected=read(path/'best_checkpoint.json')['epoch']
        for r,a in zip(csv.DictReader((path/'metrics/metrics_epoch.csv').open()),audits):
            source_rows.append(dict(experiment=tag,epoch=int(r['epoch']),val_loss=float(r['val_loss']),roi_loss=a['conditional_loss'],roi_input_detached=a.get('conditional_input_detached',False)))
        for label,lo,hi in [('before_onset',1,25),('onset_through_selected029',26,29),('after_refresh025',26,35),('full100',1,100)]:
            group=[g for a in audits[lo-1:hi] for g in a['gradient_checks'] if g['grl_coeff']>0 and g['detection']>0]
            for branch,key in [('domain','domain_det_cosine'),('conditional','conditional_detection_cosine')]:
                g=[r for r in group if r[branch]>0 and key in r]
                gradients.append(dict(experiment=tag,window=label,branch=branch,probes=len(g),weighted_ratio_median=float(np.median([r[branch]/r['detection'] for r in g])) if g else 0.,cosine_median=float(np.median([r[key] for r in g])) if g else None))
    csv_write(ROOT/'full_source_gradient_comparison.csv',gradients);csv_write(ROOT/'full_source_validation.csv',source_rows)
    head=read(ROOT/'selected_head_audit/selected_best/head_tracking/completion.json')
    lines=['# C05完整结论与接续依据','',
        f"C05完成100轮seed11，最低源验证检测loss选择第29轮检测EMA，loss={best['val_loss']:.9f}。标准单视图七域9433张、源探针及配对头复核通过。所选权重经历25轮刷新与26—29轮ROI特征对抗。",'',
        '|实验|七域AP50/%|源三域/%|未见四域/%|','|---|---|---|---|']
    for r in means:lines.append('|'+r['experiment']+'|'+ '|'.join(f"{100*float(r[k+'_voc_map50']):.6f}" for k in ['all7','source3','target4'])+'|')
    lines+=['',f"C05相对C01差{effects['all7']:+.6f}/{effects['source3']:+.6f}/{effects['target4']:+.6f}pp。七域有所提高，但源/未见取舍仍在，未超过M04或T02，未达0.41。不能由单seed差异宣称稳定泛化收益。",'',
        '|层|类别探针BA差/百分点|配对图像bootstrap95%区间/百分点|','|---|---|---|']
    for r in category:lines.append(f"|{r['layer']}|{100*r['delta']:+.6f}|[{100*r['delta_ci_low']:+.6f},{100*r['delta_ci_high']:+.6f}]|")
    lines+=['','200次描述性配对图像bootstrap，未作多重比较校正；检测已见源图像，held-out只指探针划分。','',
        f"C05所选配对头原CE={head['original_test_ce']:.6f}，类别先验={head['class_prior_test_ce']:.6f}；固定Student适应20轮后CE={head['adapted_test_ce']:.6f}，适应减原头区间{head['adapted_minus_original_ci']}，类内置换使CE增加{head['adapted_within_class_shuffle_ce_delta']:.6f}。这表明表示仍含可利用域信息且头有适应余地，不能将原头CE升高等同于移除域信息或检测改善。不同模型表示和目标不同，绝对CE不直接支持机制优劣。",'',
        '前25轮ROI特征梯度为0、ROI头仍训练；26轮起连接、权重固定，全部源轨迹与既有梯度CSV保存。后续刷新不解释29轮模型，域梯度/检测梯度范数变化不替代检测收益。','',
        '## 下一步','',
        '不扩启用时间网格。round16已完成F25/F29、H25/H29、q0/q25源交叉重放，复用29轮缓存：目标替换效应-0.029693、固定旧头下表示变化+0.640052、同期头变化-0.423211；顺序分解不构成独立训练因果。结合启用首步GRL=0.848284及实际反馈梯度增强，C07直接对照C05，仅令ROI DANN从26轮启用后累计、按剩余75轮归一化；原gamma10、启用时间、固定权重和图像全局GRL保持。源证据和独立计划位于round16/诊断结果.md及round17/实验计划.md。C06既定自动评估链保持，所有旧产物保留，FAB不变。']
    (ROOT/'完整结论.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion_analysis.json',dict(complete=True,epochs=100,selected_epoch=29,selected_refreshes=[25],images=9433,selected_roi_feedback_epochs=[26,29],ap_delta_percentage_points=effects,source_paired_probe_bootstrap=200,source_head_audit_complete=True,unseen_ap_used_for_training_decision=False,success=False,next_mechanism='C07 source-backed local ROI DANN clock after completed D16 decomposition; direct C05; no grid'))
    print('C05_COMPLETION_ANALYZED',category,flush=True)


if __name__=='__main__':main()
