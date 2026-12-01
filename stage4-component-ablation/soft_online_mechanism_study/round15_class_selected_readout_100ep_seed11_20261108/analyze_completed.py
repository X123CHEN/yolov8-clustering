"""C06 full-protocol verification and paired source probe comparison."""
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
    assert int(min(metrics,key=lambda r:float(r['val_loss']))['epoch'])==best['epoch']==26
    assert 'GT-selected' in cfg['conditional_head'] and cfg['conditional_head_parameters']==67208
    evaluation=read(folder/'testing/completion.json');ec=read(folder/'testing/evaluation_config.json')
    assert evaluation['images']==9433 and evaluation['domains_completed']==7 and not ec['tta']
    assert ec['weights']==str(folder/'best_epoch_weights.pth')
    per=list(csv.DictReader((folder/'testing/summary.csv').open()));assert len(per)==7 and sum(int(r['images']) for r in per)==9433
    means=list(csv.DictReader((ROOT/'comparison.csv').open()));candidate=next(r for r in means if r['experiment']=='C06');control=next(r for r in means if r['experiment']=='C02')
    for split,items in [('all7',per),('source3',[r for r in per if r['domain'] in ['Japan','India','United_States']]),('target4',[r for r in per if r['domain'] not in ['Japan','India','United_States']])]:
        assert np.isclose(float(candidate[split+'_voc_map50']),np.mean([float(r['voc_map50']) for r in items]),atol=1e-14)
    rows=[]
    for layer in [2,3]:
        for probe,classes in [('roi_category',4),('roi_initial_domain',2),('image_initial_domain',2)]:
            name=f'feat{layer}_{probe}_test_predictions.npz'
            with np.load(Path(ref['direct_control_root'])/'results/probes/C02'/name) as a,np.load(ROOT/'results/probes/C06'/name) as b:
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
            for i,metric in enumerate(names):rows.append(dict(layer=layer,probe=probe,metric=metric,C02=float(before[i]),C06=float(after[i]),delta=float(after[i]-before[i]),delta_ci_low=float(low[i]),delta_ci_high=float(high[i]),samples=len(truth),images=len(unique),bootstrap_repeats=200,seed=11))
    csv_write(ROOT/'paired_source_probe_comparison.csv',rows)
    effects={split:100*(float(candidate[split+'_voc_map50'])-float(control[split+'_voc_map50'])) for split in ['all7','source3','target4']}
    category=[r for r in rows if r['probe']=='roi_category' and r['metric']=='balanced_accuracy']
    import json
    gradients=[];trajectory=[]
    for tag,path in [('C02',c01),('C06',folder)]:
        audits=[json.loads(line) for line in (path/'epoch_audit.jsonl').read_text().splitlines()];assert len(audits)==100
        for row,audit in zip(csv.DictReader((path/'metrics/metrics_epoch.csv').open()),audits):
            trajectory.append(dict(experiment=tag,epoch=int(row['epoch']),source_val_loss=float(row['val_loss']),roi_loss=audit['conditional_loss']))
        for label,lo,hi in [('before_first_refresh',1,25),('selected_prefix',1,26),('after_refresh025',26,35),('full100',1,100)]:
            group=[g for a in audits[lo-1:hi] for g in a['gradient_checks'] if g['grl_coeff']>0 and g['detection']>0]
            for branch,key in [('domain','domain_det_cosine'),('conditional','conditional_detection_cosine')]:
                group_branch=[g for g in group if g[branch]>0 and key in g]
                gradients.append(dict(experiment=tag,window=label,branch=branch,probes=len(group_branch),weighted_ratio_median=float(np.median([g[branch]/g['detection'] for g in group_branch])),cosine_median=float(np.median([g[key] for g in group_branch])),negative_cosine_fraction=float(np.mean([g[key]<0 for g in group_branch]))))
    csv_write(ROOT/'full_source_gradient_comparison.csv',gradients);csv_write(ROOT/'full_source_validation.csv',trajectory)
    head=read(ROOT/'selected_head_audit/selected_best/head_tracking/completion.json')
    lines=['# C06完整结论与接续依据','',
        f"C06完成100轮seed11，最低源验证检测loss选择26轮检测EMA，loss={best['val_loss']:.9f}；标准单视图七域9433张、源探针与配对Student/域头复核均核验通过。只经历25轮刷新。C02为直接对照，C01/M04/T02为参照。",'',
        '|实验|七域AP50/%|源三域/%|未见四域/%|','|---|---|---|---|']
    for r in means:lines.append('|'+r['experiment']+'|'+ '|'.join(f"{100*float(r[k+'_voc_map50']):.6f}" for k in ['all7','source3','target4'])+'|')
    lines+=['',f"相对C02七域/源三域/未见四域分别{effects['all7']:+.6f}/{effects['source3']:+.6f}/{effects['target4']:+.6f}pp。当前类别选择输出层未改善七域，未达0.41；源/未见存在取舍。不能把未见单项上升当作整体成功，也不能把单seed结果泛化为类别条件机制必然无效。",'',
        '|层|类别探针BA差/百分点|配对图像bootstrap95%区间/百分点|','|---|---|---|']
    for r in category:lines.append(f"|{r['layer']}|{100*r['delta']:+.6f}|[{100*r['delta_ci_low']:+.6f},{100*r['delta_ci_high']:+.6f}]|")
    lines+=['','200次描述性图像配对bootstrap，未作多重比较校正；检测器此前已见源图像，held-out仅指探针。探针不能单独证明类别保护或损伤的因果机制。','',
        f"所选配对ROI头CE={head['original_test_ce']:.6f}，类别先验={head['class_prior_test_ce']:.6f}，固定Student适应20轮后={head['adapted_test_ce']:.6f}，适应减原头95%区间={head['adapted_minus_original_ci']}。仍有适应余地；不同模型实际目标、表示与头容量不同，绝对CE不直接构成优劣判断。更低域CE不能替代检测收益。",'',
        'C06仍共享98.46%头参数，但总数66434→67208，新增774，不能宣称完全等参数。启动初始化及50轮核验已确认类别输出选择实际生效。完整源验证/既有梯度CSV保留，后续刷新不用于解释26轮选权。','',
        '## 接续决定','',
        '不扩大输出层数、宽度、权重或头优化网格，不把C06叠加到C07。现有源Student ROI缓存的类别选择头重放已完成：真实选择CE0.678151，三种错误输出的平均CE0.744761，错配增量0.066610、配对95%区间[0.059081,0.074348]。类别索引被实际利用，但原头仍高于类别先验0.664867，不能排除类别先验贡献，也不能证明Student类别保护；无新的GPU提取或模型训练。详情见selected_readout_audit/诊断结果.md。独立C07已依据C05源边界分解启动，以C05为直接对照，仅改变ROI GRL的启用后累计进度，保持其原100轮。需要C07结果的后续训练等待完整源证据，不重复启动。', '',
        '所有新结果在本批目录，旧源码/配置/权重及结果保留。未见AP不用于训练决策；FAB维持原实现。模型继续按50/100轮、完成或故障事件接续，等待期间不轮询。']
    (ROOT/'完整结论.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion_analysis.json',dict(complete=True,epochs=100,selected_epoch=26,selected_refreshes=[25],images=9433,direct_control='C02',ap_delta_percentage_points=effects,source_paired_probe_bootstrap=200,new_gpu_jobs=0,unseen_ap_used_for_training_decision=False,category_selected_readout_detection_gain_supported=False,success=False,next_mechanism='Continue existing source-backed C07; cached source readout audit; no head grid or duplicate training'))
    print('C06_COMPLETION_ANALYZED',category,effects,flush=True)


if __name__=='__main__':main()
