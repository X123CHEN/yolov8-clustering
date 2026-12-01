"""C04 full-protocol verification and paired source probe comparison."""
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
    assert int(min(metrics,key=lambda r:float(r['val_loss']))['epoch'])==best['epoch']==26
    assert 'GT onehot' in cfg['conditional_head'] and cfg['conditional_head_pre_steps']==1
    evaluation=read(folder/'testing/completion.json');ec=read(folder/'testing/evaluation_config.json')
    assert evaluation['images']==9433 and evaluation['domains_completed']==7 and not ec['tta']
    assert ec['weights']==str(folder/'best_epoch_weights.pth')
    per=list(csv.DictReader((folder/'testing/summary.csv').open()));assert len(per)==7 and sum(int(r['images']) for r in per)==9433
    means=list(csv.DictReader((ROOT/'comparison.csv').open()));candidate=next(r for r in means if r['experiment']=='C04');control=next(r for r in means if r['experiment']=='C01')
    for split,items in [('all7',per),('source3',[r for r in per if r['domain'] in ['Japan','India','United_States']]),('target4',[r for r in per if r['domain'] not in ['Japan','India','United_States']])]:
        assert np.isclose(float(candidate[split+'_voc_map50']),np.mean([float(r['voc_map50']) for r in items]),atol=1e-14)
    rows=[]
    for layer in [2,3]:
        for probe,classes in [('roi_category',4),('roi_initial_domain',2),('image_initial_domain',2)]:
            name=f'feat{layer}_{probe}_test_predictions.npz'
            with np.load(study/'results/probes/C01'/name) as a,np.load(ROOT/'results/probes/C04'/name) as b:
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
            for i,metric in enumerate(names):rows.append(dict(layer=layer,probe=probe,metric=metric,C01=float(before[i]),C04=float(after[i]),delta=float(after[i]-before[i]),delta_ci_low=float(low[i]),delta_ci_high=float(high[i]),samples=len(truth),images=len(unique),bootstrap_repeats=200,seed=11))
    csv_write(ROOT/'paired_source_probe_comparison.csv',rows)
    effects={split:100*(float(candidate[split+'_voc_map50'])-float(control[split+'_voc_map50'])) for split in ['all7','source3','target4']}
    category=[r for r in rows if r['probe']=='roi_category' and r['metric']=='balanced_accuracy']
    import json
    gradient_rows=[];source_rows=[];update_counts={}
    for tag,path in [('C01',c01),('C04',folder)]:
        audits=[json.loads(line) for line in (path/'epoch_audit.jsonl').read_text().splitlines()]
        assert len(audits)==100
        trajectory=list(csv.DictReader((path/'metrics/metrics_epoch.csv').open()))
        selected=read(path/'best_checkpoint.json')['epoch']
        if tag=='C04':
            update_counts=dict(extra_head_updates=sum(a['conditional_pre_updates'] for a in audits),
                selected_extra_head_updates=sum(a['conditional_pre_updates'] for a in audits[:selected]),
                epochs_with_extra_updates=sum(a['conditional_pre_updates']>0 for a in audits))
        for i,row in enumerate(trajectory):
            a=audits[i]
            source_rows.append(dict(experiment=tag,epoch=int(row['epoch']),val_loss=float(row['val_loss']),roi_loss=a['conditional_loss'],
                roi_before_extra_step_loss=a.get('conditional_pre_loss'),extra_head_updates=a.get('conditional_pre_updates',0)))
        for label,lo,hi in [('before_first_refresh',1,25),('matched_prefix_through026',1,26),('own_selected_prefix',1,selected),('after_refresh025',26,35),('full100',1,100)]:
            group=[g for a in audits[lo-1:hi] for g in a['gradient_checks'] if g['grl_coeff']>0 and g['detection']>0]
            for branch,cosine in [('domain','domain_det_cosine'),('conditional','conditional_detection_cosine')]:
                g=[x for x in group if x[branch]>0 and cosine in x]
                values=np.asarray([x[cosine] for x in g]);ratio=np.asarray([x[branch]/x['detection'] for x in g])
                gradient_rows.append(dict(experiment=tag,window=label,epoch_start=lo,epoch_end=hi,branch=branch,probes=len(g),
                    weighted_domain_detection_norm_median=float(np.median(ratio)),cosine_median=float(np.median(values)),negative_cosine_fraction=float(np.mean(values<0))))
    csv_write(ROOT/'full_source_gradient_comparison.csv',gradient_rows)
    csv_write(ROOT/'full_source_validation.csv',source_rows)
    head=list(csv.DictReader((ROOT/'selected_head_audit/comparison.csv').open()))
    lines=['# C04完整结论与接续依据','',
        f"C04完成100轮seed11，最低源验证检测loss选择第26轮检测EMA，loss={best['val_loss']:.9f}；标准单视图七域9433张、源探针与配对Student/头复核均已核验。只经历第25轮刷新。",'',
        '|实验|七域AP50/%|源三域/%|未见四域/%|','|---|---|---|---|']
    for r in means:lines.append('|'+r['experiment']+'|'+ '|'.join(f"{100*float(r[k+'_voc_map50']):.6f}" for k in ['all7','source3','target4'])+'|')
    lines += ['',f"相对C01七域/源三域/未见四域分别{effects['all7']:+.6f}/{effects['source3']:+.6f}/{effects['target4']:+.6f}个百分点。七域40.416992%，未达0.41。微小单seed差异不构成稳定泛化收益；当前结果未支持额外一次头更新带来明确整体改善，不扩展步数或学习率网格。",'',
        '## 源机制证据','',
        f"100轮额外头步共{update_counts['extra_head_updates']}次，所选26轮前共{update_counts['selected_extra_head_updates']}次；原核验已确认所选头Adam步数为额外步数的2倍、Student仍按原主流程更新。额外步的Student输入detach，主反馈保持原类别条件、实际目标和固定权重。",'',
        '|层|类别探针BA差/百分点|配对图像bootstrap95%区间/百分点|','|---|---|---|']
    for r in category:lines.append(f"|{r['layer']}|{100*r['delta']:+.6f}|[{100*r['delta_ci_low']:+.6f},{100*r['delta_ci_high']:+.6f}]|")
    lines+=['','区间为200次图像配对bootstrap，未作多重比较校正，仅描述单seed同源探针。probe-test源图像此前已被检测训练见过。','',
        '|实验|实际目标熵|原头减类别先验CE|冻结Student适应后CE|适应减原头95%区间|','|---|---|---|---|---|']
    for r in head:lines.append('|'+r['experiment']+'|'+ '|'.join(f"{float(r[k]):.6f}" for k in ['target_entropy','original_minus_class_prior','adapted_ce'])+f"|[{float(r['adapted_minus_original_ci_low']):+.6f},{float(r['adapted_minus_original_ci_high']):+.6f}]|")
    lines+=['','C04固定Student后适应20轮仍显著优于原头和类别先验，域头仍有适应余地。其原头减先验CE差与冻结适应幅度数值较小，但两组表示、目标及选权轮不同，不能直接归因为更小的动态时滞。该诊断不改变检测权重。','',
        '|实验|窗口|分支|加权域/检测梯度范数中位数|余弦中位数|负余弦比例|','|---|---|---|---|---|---|']
    for r in gradient_rows:
        if r['window'] not in ['matched_prefix_through026','after_refresh025']:continue
        lines.append(f"|{r['experiment']}|{r['window']}|{r['branch']}|{r['weighted_domain_detection_norm_median']:.8f}|{r['cosine_median']:+.8f}|{r['negative_cosine_fraction']:.4f}|")
    lines+=['','梯度为训练时已有feat3探针，完整窗口CSV另存；26—35轮窗口只说明训练反馈，不用于解释只到26轮的检测权重。源验证与梯度分别记录，不把域判别CE、特征探针或梯度范数替代检测收益。','',
        '## 接续','',
        'C05已在独立round13检验前25轮仅训练ROI头、第26轮启用Student ROI反馈，保持原完整100轮。C06已在round15登记，直接对照C02，仅把共享输出改为按GT类别选择的轻量输出；源依据是类别依赖偏移方向和既有条件输入匹配探针，独立于C04/C05，不因本次未见AP选择方向。优先接续已准备C06，不新增重复训练，不开展头步数/lr网格。', '',
        'GPU启动前重新检查授权0/1/4/5的进程、用户与显存；保留全部旧结果、固定100轮seed11与源验证选检测EMA、标准单视图七域。FAB保持原实现。等待期间只在50轮/完成/故障事件开展模型分析。']
    (ROOT/'完整结论.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion_analysis.json',dict(complete=True,epochs=100,selected_epoch=26,selected_refreshes=[25],images=9433,
        ap_delta_percentage_points=effects,source_paired_probe_bootstrap=200,source_head_audit_complete=True,head_update_counts=update_counts,
        unseen_ap_used_for_training_decision=False,clear_detection_gain_supported=False,
        next_mechanism='Continue existing C05/GPU4 and verified C06/GPU5; no duplicate or critic-step/lr grid'))
    print('C04_COMPLETION_ANALYZED',category,update_counts,flush=True)


if __name__=='__main__':main()
