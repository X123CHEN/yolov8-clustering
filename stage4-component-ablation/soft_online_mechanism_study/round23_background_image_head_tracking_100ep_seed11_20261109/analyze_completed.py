"""C09 full-protocol verification and paired source probe comparison."""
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
    assert int(min(metrics,key=lambda r:float(r['val_loss']))['epoch'])==best['epoch']
    assert not cfg['conditional_enabled'] and cfg['conditional_head_parameters']==0
    assert cfg['online_style_region']=='GT_box_union_background_complement' and cfg['temperature']==111.03002952565828
    evaluation=read(folder/'testing/completion.json');ec=read(folder/'testing/evaluation_config.json')
    assert evaluation['images']==9433 and evaluation['domains_completed']==7 and not ec['tta']
    assert ec['weights']==str(folder/'best_epoch_weights.pth')
    per=list(csv.DictReader((folder/'testing/summary.csv').open()));assert len(per)==7 and sum(int(r['images']) for r in per)==9433
    means=list(csv.DictReader((ROOT/'comparison.csv').open()));candidate=next(r for r in means if r['experiment']=='C09');control=next(r for r in means if r['experiment']=='C08')
    for split,items in [('all7',per),('source3',[r for r in per if r['domain'] in ['Japan','India','United_States']]),('target4',[r for r in per if r['domain'] not in ['Japan','India','United_States']])]:
        assert np.isclose(float(candidate[split+'_voc_map50']),np.mean([float(r['voc_map50']) for r in items]),atol=1e-14)
    rows=[]
    for layer in [2,3]:
        for probe,classes in [('roi_category',4),('roi_initial_domain',2),('image_initial_domain',2)]:
            name=f'feat{layer}_{probe}_test_predictions.npz'
            with np.load(Path(ref['direct_control_root'])/'results/probes/C08'/name) as a,np.load(ROOT/'results/probes/C09'/name) as b:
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
            for i,metric in enumerate(names):rows.append(dict(layer=layer,probe=probe,metric=metric,C08=float(before[i]),C09=float(after[i]),delta=float(after[i]-before[i]),delta_ci_low=float(low[i]),delta_ci_high=float(high[i]),samples=len(truth),images=len(unique),bootstrap_repeats=200,seed=11))
    csv_write(ROOT/'paired_source_probe_comparison.csv',rows)
    effects={split:100*(float(candidate[split+'_voc_map50'])-float(control[split+'_voc_map50'])) for split in ['all7','source3','target4']}
    category=[r for r in rows if r['probe']=='roi_category' and r['metric']=='balanced_accuracy']
    import json
    gradients=[];trajectory=[]
    for tag,path in [('C08',c01),('C09',folder)]:
        audits=[json.loads(line) for line in (path/'epoch_audit.jsonl').read_text().splitlines()];assert len(audits)==100
        for row,a in zip(csv.DictReader((path/'metrics/metrics_epoch.csv').open()),audits):
            trajectory.append(dict(experiment=tag,epoch=int(row['epoch']),source_val_loss=float(row['val_loss']),domain_loss=float(row['loss_generator']),last_refresh_epoch=a['last_refresh_epoch'],target_entropy=a['target_entropy']))
        for label,lo,hi in [('before_refresh',1,25),('first_feedback026_028',26,28),('after_refresh025',26,35),('after_refresh035',36,45),('full100',1,100)]:
            group=[g for a in audits[lo-1:hi] for g in a['gradient_checks'] if g['grl_coeff']>0 and g['detection']>0]
            for branch,key in [('domain','domain_det_cosine')]:
                g=[r for r in group if r[branch]>0 and key in r]
                gradients.append(dict(experiment=tag,window=label,branch=branch,probes=len(g),weighted_ratio_median=float(np.median([r[branch]/r['detection'] for r in g])) if g else 0.,cosine_median=float(np.median([r[key] for r in g])) if g else None))
    csv_write(ROOT/'full_source_gradient_comparison.csv',gradients);csv_write(ROOT/'full_source_validation.csv',trajectory)
    selected=best['epoch'];refreshes=[e for e in range(25,100,10) if e<selected]
    lines=['# C09完整结论与接续依据','',f"完成100轮seed11，最低源验证检测loss选择第{selected}轮检测EMA，loss={best['val_loss']:.9f}，经历刷新{refreshes}；标准单视图七域9433张及源探针核验通过。唯一改动为第26轮起每批原图像域头额外一次detached预优化，BN运行统计每批一次。",'', '|实验|七域AP50/%|源三域/%|未见四域/%|','|---|---:|---:|---:|']
    for r in means:lines.append('|'+r['experiment']+'|'+ '|'.join(f"{100*float(r[k+'_voc_map50']):.6f}" for k in ['all7','source3','target4'])+'|')
    lines+=['',f"相对直接对照C08七域/源三域/未见四域分别{effects['all7']:+.6f}/{effects['source3']:+.6f}/{effects['target4']:+.6f}个百分点。",'', '|层|源类别BA差/百分点|配对图像bootstrap95%区间/百分点|','|---|---:|---|']
    for r in category:lines.append(f"|feat{r['layer']}|{100*r['delta']:+.6f}|[{100*r['delta_ci_low']:+.6f},{100*r['delta_ci_high']:+.6f}]|")
    lines+=['','单seed、200次描述性配对bootstrap，未作多重比较校正；源探针图像为检测器训练图像。后期反馈不能解释更早所选权重，域CE降低不代替检测收益。未见AP不用于训练决策；是否接续由源证据判断，不扩头步数/lr网格，FAB保持。']
    lines += ['','## 源反馈与后续决策\n\n首次26—28轮已有加权域/检测梯度范数比中位数C08/C09约0.002927/0.002851，余弦约-0.000450/-0.000421，差异小；后期范数降低不解释早期28轮权重，也不等于更好同步。固定S0/T0、目标、损失权重及FAB均保持。\n\n后续登记两项独立源诊断并行，不预设C10：round24复用round22全部已完成特征，交叉分解原/适应头参数与BN缓冲、比较eval及train批统计；round25比较同源图缓存/当前原图/几何/完整训练增强的目标敏感性。前者在GPU1，后者C08/C09在GPU0/4，各次启动已重新检查授权空闲卡。没有重复训练或既有特征提取。[头BN计划](../round24_image_head_BN_decomposition_20261110/实验计划.md) · [增强目标计划](../round25_augmentation_target_consistency_20261110/实验计划.md)。\n\n头eval CE变低或增强下目标变化均不自动证明实际训练监督有害；诊断完成后基于源证据判断下一项单机制，不使用未见AP，不扩无依据网格。FAB保持。']
    (ROOT/'完整结论.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion_analysis.json',dict(complete=True,epochs=100,selected_epoch=selected,selected_refreshes=refreshes,images=9433,direct_control='C08',ap_delta_percentage_points=effects,source_paired_probe_bootstrap=200,unseen_ap_used_for_training_decision=False,success=float(candidate['all7_voc_map50'])>=.41))
    print('C09_COMPLETION_ANALYZED',category,effects,flush=True)


if __name__=='__main__':main()
