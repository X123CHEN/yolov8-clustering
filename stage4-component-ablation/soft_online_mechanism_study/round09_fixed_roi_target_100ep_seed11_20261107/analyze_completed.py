"""C03 source-paired uncertainty, fixed-target trace and direct-control completion evidence."""
import csv
from pathlib import Path
import numpy as np
from common import ROOT,read,write,csv_write


def score(cm):return np.diag(cm)/np.maximum(cm.sum(1),1)


def main():
    ref=read(ROOT/'study_reference.json');study=Path(ref['C01_study']);folder=ROOT/ref['name'];c01=Path(ref['C01_run'])
    assert read(ROOT/'final_verification.json')['passed']
    metrics=list(csv.DictReader((folder/'metrics/metrics_epoch.csv').open()))
    assert len(metrics)==100 and int(min(metrics,key=lambda r:float(r['val_loss']))['epoch'])==26
    per=list(csv.DictReader((folder/'testing/summary.csv').open()));assert len(per)==7 and sum(int(r['images']) for r in per)==9433
    comparison=list(csv.DictReader((ROOT/'comparison.csv').open()));candidate=next(r for r in comparison if r['experiment']=='C03');control=next(r for r in comparison if r['experiment']=='C01')
    for split,selected in [('all7',per),('source3',[r for r in per if r['domain'] in ['Japan','India','United_States']]),('target4',[r for r in per if r['domain'] not in ['Japan','India','United_States']])]:
        assert np.isclose(float(candidate[split+'_voc_map50']),np.mean([float(r['voc_map50']) for r in selected]),atol=1e-14)
    rows=[]
    for layer in [2,3]:
        for probe,classes in [('roi_category',4),('roi_initial_domain',2),('image_initial_domain',2)]:
            name=f'feat{layer}_{probe}_test_predictions.npz'
            with np.load(study/'results/probes/C01'/name) as a,np.load(ROOT/'results/probes/C03'/name) as b:
                truth=a['truth'].copy();old=a['prediction'].copy();new=b['prediction'].copy();ids=a['image_index'].copy()
                assert np.array_equal(truth,b['truth']) and np.array_equal(ids,b['image_index'])
            unique,inverse=np.unique(ids,return_inverse=True);old_cm=np.zeros((len(unique),classes*classes),dtype=np.int64);new_cm=old_cm.copy()
            np.add.at(old_cm,(inverse,truth*classes+old),1);np.add.at(new_cm,(inverse,truth*classes+new),1)
            before=score(old_cm.sum(0).reshape(classes,classes));after=score(new_cm.sum(0).reshape(classes,classes))
            rng=np.random.default_rng(11);boot=[]
            for _ in range(200):
                weights=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)))
                difference=score((weights@new_cm).reshape(classes,classes))-score((weights@old_cm).reshape(classes,classes))
                boot.append(np.r_[difference.mean(),difference])
            low,high=np.quantile(boot,[.025,.975],axis=0);old_values=np.r_[before.mean(),before];new_values=np.r_[after.mean(),after]
            names=['balanced_accuracy']+(['D00','D10','D20','D40'] if classes==4 else ['cluster0_recall','cluster1_recall'])
            for i,metric in enumerate(names):rows.append(dict(layer=layer,probe=probe,metric=metric,C01=float(old_values[i]),C03=float(new_values[i]),delta=float(new_values[i]-old_values[i]),delta_ci_low=float(low[i]),delta_ci_high=float(high[i]),samples=len(truth),images=len(unique),bootstrap_repeats=200,seed=11))
    csv_write(ROOT/'paired_source_probe_comparison.csv',rows)
    refresh=[]
    initial=np.load(folder/'roi_initial_soft.npy');initial_entropy=float(-(initial*np.log(np.maximum(initial,1e-30))).sum(1).mean())
    for epoch in range(25,100,10):
        with np.load(folder/'domain_cache'/f'epoch_{epoch:03d}.npz') as q:
            current=q['soft'];js=.5*((initial*np.log(np.maximum(initial,1e-30)/np.maximum((initial+current)/2,1e-30))).sum(1)+(current*np.log(np.maximum(current,1e-30)/np.maximum((initial+current)/2,1e-30))).sum(1)).mean()
            refresh.append(dict(epoch=epoch,roi_target_entropy=initial_entropy,image_target_entropy=float(-(current*np.log(np.maximum(current,1e-30))).sum(1).mean()),roi_image_target_js=float(js),roi_image_hard_disagreement=float(np.mean(initial.argmax(1)!=current.argmax(1)))))
    csv_write(ROOT/'roi_image_target_comparison.csv',refresh)
    effects={split:100*(float(candidate[split+'_voc_map50'])-float(control[split+'_voc_map50'])) for split in ['all7','source3','target4']}
    parts=['# C03完整结论与接续依据','',
        f"100轮、源验证最低检测loss选择第26轮检测EMA、标准单视图七域9433张已核验。相对直接对照C01，七域/源三域/未见四域VOC AP50差分别为{effects['all7']:+.6f}/{effects['source3']:+.6f}/{effects['target4']:+.6f}个百分点。C03七域40.362415%，未达0.41；差异很小，不解释为稳定退化或等价性证明。",'',
        '## 源证据','',
        '固定ROI初始目标与动态图像目标的来源在八次刷新首batch均核验通过；roi_image_target_comparison.csv记录两种目标的熵/JS及硬标签差异。完整训练经历八次刷新，但正式第26轮仅经历首次25轮刷新，且只有一轮实际目标分离训练；后续稳定性不解释更早的选权。','',
        '|层|类别探针BA差/百分点|同图像配对95%区间/百分点|','|---|---|---|']
    category=[r for r in rows if r['probe']=='roi_category' and r['metric']=='balanced_accuracy']
    for r in category:parts.append(f"|{r['layer']}|{100*r['delta']:+.6f}|[{100*r['delta_ci_low']:+.6f},{100*r['delta_ci_high']:+.6f}]|")
    parts+=['','区间仅为200次描述性图像bootstrap，未做多重比较校正；held-out属于源探针划分，检测器已见过这些源图像。初始域标签跨模型固定。不能从探针或单seed小差异宣称类别保护或因果。','',
        '## 否定条件与下一项','',
        '当前结果没有支持“仅固定ROI初始目标即可带来类别保护或检测收益”。不据此继续目标率/温度网格，也不把动态ROI目标判定为唯一瓶颈。C02类别输入和C04头更新频次的完整配对结果仍各自保留，不由本组替代。','',
        '下一项独立探索为C05：ROI头从第一轮按原权重学习，前25轮仅detach Student ROI输入，第26轮起恢复原条件GRL。依据是既有源冻结Student诊断中头仍有适应余地，以及C01/C03源类别保护没有明确改善；不是根据未见AP挑选时机。启用点固定采用现有首次刷新边界，不搜索时机、强度或学习率。C04检验每批头优化频次，C05检验Student反馈何时启用，互不依赖；不能预先声称前期对抗有害。','',
        '旧实验源码/配置/权重/结果保持；C05使用独立round13目录及启动检查。仍保持100轮seed11、源验证检测loss选EMA、标准七域和FAB原实现。']
    (ROOT/'完整结论.md').write_text('\n'.join(parts)+'\n')
    write(ROOT/'completion_analysis.json',dict(complete=True,epochs=100,selected_epoch=26,selected_refreshes=[25],images=9433,ap_delta_percentage_points=effects,source_paired_probe_bootstrap=200,new_gpu_jobs_for_analysis=0,unseen_ap_used_for_training_decision=False,hypothesis_supported=False,hypothesis_scope='fixed initial ROI q alone improves current implementation',next_independent_mechanism='C05 delayed ROI-to-Student feedback with head training throughout'))
    print('C03_COMPLETION_ANALYZED',category,flush=True)


if __name__=='__main__':main()
