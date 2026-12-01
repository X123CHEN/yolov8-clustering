"""C10 full-protocol verification and paired source probe comparison."""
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
    means=list(csv.DictReader((ROOT/'comparison.csv').open()));candidate=next(r for r in means if r['experiment']=='C10');control=next(r for r in means if r['experiment']=='C08')
    for split,items in [('all7',per),('source3',[r for r in per if r['domain'] in ['Japan','India','United_States']]),('target4',[r for r in per if r['domain'] not in ['Japan','India','United_States']])]:
        assert np.isclose(float(candidate[split+'_voc_map50']),np.mean([float(r['voc_map50']) for r in items]),atol=1e-14)
    rows=[]
    for layer in [2,3]:
        for probe,classes in [('roi_category',4),('roi_initial_domain',2),('image_initial_domain',2)]:
            name=f'feat{layer}_{probe}_test_predictions.npz'
            with np.load(Path(ref['direct_control_root'])/'results/probes/C08'/name) as a,np.load(ROOT/'results/probes/C10'/name) as b:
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
            for i,metric in enumerate(names):rows.append(dict(layer=layer,probe=probe,metric=metric,C08=float(before[i]),C10=float(after[i]),delta=float(after[i]-before[i]),delta_ci_low=float(low[i]),delta_ci_high=float(high[i]),samples=len(truth),images=len(unique),bootstrap_repeats=200,seed=11))
    csv_write(ROOT/'paired_source_probe_comparison.csv',rows)
    effects={split:100*(float(candidate[split+'_voc_map50'])-float(control[split+'_voc_map50'])) for split in ['all7','source3','target4']}
    category=[r for r in rows if r['probe']=='roi_category' and r['metric']=='balanced_accuracy']
    import json
    gradients=[];trajectory=[]
    for tag,path in [('C08',c01),('C10',folder)]:
        audits=[json.loads(line) for line in (path/'epoch_audit.jsonl').read_text().splitlines()];assert len(audits)==100
        for row,a in zip(csv.DictReader((path/'metrics/metrics_epoch.csv').open()),audits):
            trajectory.append(dict(experiment=tag,epoch=int(row['epoch']),source_val_loss=float(row['val_loss']),domain_loss=float(row['loss_generator']),last_refresh_epoch=a['last_refresh_epoch'],last_assignment_epoch=a.get('last_assignment_epoch',a['last_refresh_epoch']),target_entropy=a['target_entropy']))
        for label,lo,hi in [('before_new_assignments',1,26),('first_assignment_feedback027_028',27,28),('after_center025',27,35),('after_refresh035',36,45),('full100',1,100)]:
            group=[g for a in audits[lo-1:hi] for g in a['gradient_checks'] if g['grl_coeff']>0 and g['detection']>0]
            for branch,key in [('domain','domain_det_cosine')]:
                g=[r for r in group if r[branch]>0 and key in r]
                gradients.append(dict(experiment=tag,window=label,branch=branch,probes=len(g),weighted_ratio_median=float(np.median([r[branch]/r['detection'] for r in g])) if g else 0.,cosine_median=float(np.median([r[key] for r in g])) if g else None))
    csv_write(ROOT/'full_source_gradient_comparison.csv',gradients);csv_write(ROOT/'full_source_validation.csv',trajectory)
    selected=best['epoch'];centers=[e for e in range(25,100,10) if e<selected];assignments=[e for e in range(26,selected) if e not in centers]
    lines=['# C10完整结论与接续依据','',f"完整100轮seed11，最低源验证检测loss选{selected}轮检测EMA，loss={best['val_loss']:.9f}；中心刷新{centers}、新增固定中心赋值{assignments}。标准单视图七域9433张和源探针核验通过。",'', '|实验|七域AP50/%|源三域/%|未见四域/%|','|---|---:|---:|---:|']
    for r in means:lines.append('|'+r['experiment']+'|'+ '|'.join(f"{100*float(r[k+'_voc_map50']):.6f}" for k in ['all7','source3','target4'])+'|')
    if not assignments:
        lines+=['','所选权重未经历新增固定中心赋值。正式AP与探针对照为C10第26轮和C08第28轮两个所选模型，不能把差值解释为新增赋值的检测或类别保护因果效应。完整训练已执行67次新增赋值，但原源选权规则未选中干预后的权重，不改变规则补选或另测未见AP。']
    lines+=['',f"相对C08七域/源三域/未见四域分别{effects['all7']:+.6f}/{effects['source3']:+.6f}/{effects['target4']:+.6f}个百分点。",'', '|层|源类别BA差/百分点|配对图像bootstrap95%区间/百分点|','|---|---:|---|']
    for r in category:lines.append(f"|feat{r['layer']}|{100*r['delta']:+.6f}|[{100*r['delta_ci_low']:+.6f},{100*r['delta_ci_high']:+.6f}]|")
    lines+=['','单seed、200次描述性配对bootstrap，未作多重比较校正；源探针图像为检测器训练图像。软目标新鲜度或即时梯度变化不替代检测收益；后期赋值更新不能解释更早所选权重。后续机制依据源训练/源验证，不扩赋值/中心频次和权重网格，FAB保持。']
    lines += ['','## 选权覆盖与后续源审计\n\n下一步是两个独立源审计：round28复用C08全部28轮EMA源特征/探针，只新增C10 epoch028_before中的同28轮检测EMA。已核验C10正式26轮EMA与epoch026_before EMA逐项相同，确认正式模型未暴露。C10同28轮12742张源图/27475个ROI已在启动前确认空闲的GPU1提取完成，CPU探针对照继续；不改正式选权、不做替代权重AP。[同轮次源计划](../round28_matched028_source_audit_20261110/实验计划.md)。\n\n独立round29只复用已有目标和源元数据，CPU语义轨迹已完成。固定源验证窗口C10−C08差中位数：27—35轮+0.002300（C10更低0/9轮），36—50轮-0.002014（更低10/15），51—100轮+0.017812（更低5/50）；没有持续源优化优势。语义关联、熵和JS为代理，后期轨迹不能解释26轮正式权重。[目标语义报告](../round29_assignment_semantic_trajectory_20261110/诊断结果.md)。\n\n两批结果形成后由一次性完成事件继续源证据分析，尚未预设C11，不扩赋值/中心日程/权重网格，FAB保持。全部旧训练/权重/缓存/源码保留，未见AP不用于训练方向决策。']
    (ROOT/'完整结论.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion_analysis.json',dict(complete=True,epochs=100,selected_epoch=selected,selected_center_refreshes=centers,selected_assignment_only_updates=assignments,selected_weight_exposed_to_assignment_only_updates=bool(assignments),formal_AP_is_post_intervention_effect=bool(assignments),images=9433,direct_control='C08',ap_delta_percentage_points=effects,source_paired_probe_bootstrap=200,unseen_ap_used_for_training_decision=False,success=float(candidate['all7_voc_map50'])>=.41))
    print('C10_COMPLETION_ANALYZED',category,effects,flush=True)


if __name__=='__main__':main()
