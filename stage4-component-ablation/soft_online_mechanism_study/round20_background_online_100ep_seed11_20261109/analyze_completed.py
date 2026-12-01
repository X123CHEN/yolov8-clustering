"""C08 full-protocol verification and paired source probe comparison."""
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
    assert not cfg['conditional_enabled'] and cfg['conditional_head_parameters']==0
    assert cfg['online_style_region']=='GT_box_union_background_complement' and cfg['temperature']==111.03002952565828
    evaluation=read(folder/'testing/completion.json');ec=read(folder/'testing/evaluation_config.json')
    assert evaluation['images']==9433 and evaluation['domains_completed']==7 and not ec['tta']
    assert ec['weights']==str(folder/'best_epoch_weights.pth')
    per=list(csv.DictReader((folder/'testing/summary.csv').open()));assert len(per)==7 and sum(int(r['images']) for r in per)==9433
    means=list(csv.DictReader((ROOT/'comparison.csv').open()));candidate=next(r for r in means if r['experiment']=='C08');control=next(r for r in means if r['experiment']=='M04')
    for split,items in [('all7',per),('source3',[r for r in per if r['domain'] in ['Japan','India','United_States']]),('target4',[r for r in per if r['domain'] not in ['Japan','India','United_States']])]:
        assert np.isclose(float(candidate[split+'_voc_map50']),np.mean([float(r['voc_map50']) for r in items]),atol=1e-14)
    rows=[]
    for layer in [2,3]:
        for probe,classes in [('roi_category',4),('roi_initial_domain',2),('image_initial_domain',2)]:
            name=f'feat{layer}_{probe}_test_predictions.npz'
            with np.load(study/'results/probes/M04'/name) as a,np.load(ROOT/'results/probes/C08'/name) as b:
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
            for i,metric in enumerate(names):rows.append(dict(layer=layer,probe=probe,metric=metric,M04=float(before[i]),C08=float(after[i]),delta=float(after[i]-before[i]),delta_ci_low=float(low[i]),delta_ci_high=float(high[i]),samples=len(truth),images=len(unique),bootstrap_repeats=200,seed=11))
    csv_write(ROOT/'paired_source_probe_comparison.csv',rows)
    effects={split:100*(float(candidate[split+'_voc_map50'])-float(control[split+'_voc_map50'])) for split in ['all7','source3','target4']}
    category=[r for r in rows if r['probe']=='roi_category' and r['metric']=='balanced_accuracy']
    import json
    gradients=[];trajectory=[]
    for tag,path in [('M04',c01),('C08',folder)]:
        audits=[json.loads(line) for line in (path/'epoch_audit.jsonl').read_text().splitlines()];assert len(audits)==100
        for row,a in zip(csv.DictReader((path/'metrics/metrics_epoch.csv').open()),audits):
            trajectory.append(dict(experiment=tag,epoch=int(row['epoch']),source_val_loss=float(row['val_loss']),domain_loss=float(row['loss_generator']),last_refresh_epoch=a['last_refresh_epoch'],target_entropy=a['target_entropy']))
        for label,lo,hi in [('before_refresh',1,25),('selected_background_feedback',26,28),('after_refresh025',26,35),('after_refresh035',36,45),('full100',1,100)]:
            group=[g for a in audits[lo-1:hi] for g in a['gradient_checks'] if g['grl_coeff']>0 and g['detection']>0]
            for branch,key in [('domain','domain_det_cosine')]:
                g=[r for r in group if r[branch]>0 and key in r]
                gradients.append(dict(experiment=tag,window=label,branch=branch,probes=len(g),weighted_ratio_median=float(np.median([r[branch]/r['detection'] for r in g])) if g else 0.,cosine_median=float(np.median([r[key] for r in g])) if g else None))
    csv_write(ROOT/'full_source_gradient_comparison.csv',gradients);csv_write(ROOT/'full_source_validation.csv',trajectory)
    lines=['# C08完整结论与接续依据','',f"100轮seed11完整完成，最低源验证检测loss选第28轮检测EMA，loss={best['val_loss']:.9f}，经历刷新[25]；标准单视图七域9433张与源探针通过核验。初始目标/S0/T0/FAB分组保持，仅Online刷新使用GT框外feat1统计，没有新增ROI对抗。",'', '|实验|七域AP50/%|源三域/%|未见四域/%|','|---|---:|---:|---:|']
    for r in means:lines.append('|'+r['experiment']+'|'+ '|'.join(f"{100*float(r[k+'_voc_map50']):.6f}" for k in ['all7','source3','target4'])+'|')
    lines+=['',f"相对直接对照M04分别{effects['all7']:+.6f}/{effects['source3']:+.6f}/{effects['target4']:+.6f}个百分点。七域及源三域下降，未见四域上升；未达原始AP>=0.41。当前单seed未支持背景刷新改善整体检测，未见域指标不用于选择后续机制。",'', '|层|源类别BA差/百分点|配对图像bootstrap95%区间/百分点|','|---|---:|---|']
    for r in category:lines.append(f"|feat{r['layer']}|{100*r['delta']:+.6f}|[{100*r['delta_ci_low']:+.6f},{100*r['delta_ci_high']:+.6f}]|")
    lines+=['','200次固定图像配对bootstrap，seed11，未作多重比较校正。探针测试图像属于检测器源训练集，区间仅描述固定模型和该探针划分。','',
      '前25轮源验证及既有梯度与M04逐项一致，首个25轮刷新目标熵/JS与M04接近。C08在35/45轮JS约0.00293/0.00292，M04约0.24380/0.23207；后期目标跳变减小成立，但不能解释第28轮所选权重。全源验证和实际训练梯度按窗口保存在full_source_validation.csv及full_source_gradient_comparison.csv。域梯度相对检测仍小，未证明FAB冲突或域梯度全面压制检测。','',
      '## 接续决策','',
      'round19支持背景描述减少类别混杂的源代理证据；C08仍把对应域损失通过全图feat3回传，目标描述范围与Student梯度作用范围不同。下一项round21使用C08第25轮刷新边界及所选第28轮配对Student/图像头，在同一前向上分解GT前景/背景的域与检测梯度，并比较纯背景梯度投影。固定96张源图、实际目标/GRL/权重、无参数更新，不使用未见AP。两个锚点互相独立，可并行。','',
      '非零前景梯度本身不证明有害；只有区域能量、与检测方向的关系及投影变化支持具体问题时，才登记以C08为直接对照的单项反馈范围验证。不得将该即时反事实当成训练收益。FAB、温度、权重、日程及旧源码不改变，不扩背景面积/距离/温度网格。']
    lines=lines[:lines.index('## 接续决策')]+['## 接续决策','','round21区域梯度源诊断完成，不支持直接屏蔽前景域梯度：前景约8%面积、约15%域梯度能量、约91—93%检测梯度能量，没有持续负相关。纯背景投影没有一致改善对检测方向，未启动该候选。\n\nround22使用同一384/192张固定源划分，在C08第25/28轮配对Student/原图像头上仅适应头20轮，原Adam/lr/加权CE保持。测试CE分别0.299845→0.238656、0.263387→0.235083，适应减原头95%区间分别[-0.076875,-0.045923]、[-0.036859,-0.019423]，均低于train-only常数先验0.697945。支持固定Student下原卷积图像头有适应余地；头适应同时包含BN运行统计，不能把该离线降低归结为纯参数优化，也不等于检测收益。\n\nC09已独立登记，以C08为直接对照，仅第26轮起每批额外一次detached完整feat3/实际软目标的原图像域头预优化，再执行原联合更新。额外步骤BN运行缓冲恢复，检验增加参数优化次数在每批一次正式BN统计更新下的作用；不重复Student前向，检测/FAB/背景Online/S0/T0/日程/权重保持。完整从头100轮seed11、源验证loss选检测EMA及标准单视图七域；未见AP不用于方向和参数决策，不扩步数/lr网格。']
    (ROOT/'完整结论.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion_analysis.json',dict(complete=True,epochs=100,selected_epoch=28,selected_refreshes=[25],images=9433,direct_control='M04',ap_delta_percentage_points=effects,source_paired_probe_bootstrap=200,unseen_ap_used_for_training_decision=False,success=False,next_mechanism='C09 one detached original image-head pre-step after epoch25; direct C08',regional_gradient_diagnosis_complete=True,foreground_gradient_removal_supported=False,image_head_adaptation_diagnosis_complete=True))
    print('C08_COMPLETION_ANALYZED',category,effects,flush=True)


if __name__=='__main__':main()
