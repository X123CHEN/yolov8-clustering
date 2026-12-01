"""C02 full-protocol verification and paired source probe comparison."""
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
    assert 'four constant zeros' in cfg['conditional_head']
    evaluation=read(folder/'testing/completion.json');ec=read(folder/'testing/evaluation_config.json')
    assert evaluation['images']==9433 and evaluation['domains_completed']==7 and not ec['tta']
    assert ec['weights']==str(folder/'best_epoch_weights.pth')
    per=list(csv.DictReader((folder/'testing/summary.csv').open()));assert len(per)==7 and sum(int(r['images']) for r in per)==9433
    means=list(csv.DictReader((ROOT/'comparison.csv').open()));candidate=next(r for r in means if r['experiment']=='C02');control=next(r for r in means if r['experiment']=='C01')
    for split,items in [('all7',per),('source3',[r for r in per if r['domain'] in ['Japan','India','United_States']]),('target4',[r for r in per if r['domain'] not in ['Japan','India','United_States']])]:
        assert np.isclose(float(candidate[split+'_voc_map50']),np.mean([float(r['voc_map50']) for r in items]),atol=1e-14)
    rows=[]
    for layer in [2,3]:
        for probe,classes in [('roi_category',4),('roi_initial_domain',2),('image_initial_domain',2)]:
            name=f'feat{layer}_{probe}_test_predictions.npz'
            with np.load(study/'results/probes/C01'/name) as a,np.load(ROOT/'results/probes/C02'/name) as b:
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
            for i,metric in enumerate(names):rows.append(dict(layer=layer,probe=probe,metric=metric,C01=float(before[i]),C02=float(after[i]),delta=float(after[i]-before[i]),delta_ci_low=float(low[i]),delta_ci_high=float(high[i]),samples=len(truth),images=len(unique),bootstrap_repeats=200,seed=11))
    csv_write(ROOT/'paired_source_probe_comparison.csv',rows)
    effects={split:100*(float(candidate[split+'_voc_map50'])-float(control[split+'_voc_map50'])) for split in ['all7','source3','target4']}
    category=[r for r in rows if r['probe']=='roi_category' and r['metric']=='balanced_accuracy']
    lines=['# C02完整结论与接续依据','',
        f"C02完成100轮，最低源验证检测loss选择第26轮检测EMA，标准单视图七域9433张与源探针核验通过。相对C01七域/源三域/未见四域VOC AP50差为{effects['all7']:+.6f}/{effects['source3']:+.6f}/{effects['target4']:+.6f}个百分点。七域40.402425%，未达0.41。",'',
        '去掉类别输入后，源域与未见域出现取舍，七域差异极小；这没有支持当前拼接类别输入的统一收益，也不证明类别条件对齐这个方向无效。两组均含相同ROI约束，不能将其差异当作新增ROI约束相对M04的单独贡献。C02/C01都未超过M04或T02，不开展无依据强度网格。','',
        '|层|类别探针BA差/百分点|同图像配对95%区间/百分点|','|---|---|---|']
    for r in category:lines.append(f"|{r['layer']}|{100*r['delta']:+.6f}|[{100*r['delta_ci_low']:+.6f},{100*r['delta_ci_high']:+.6f}]|")
    lines+=['','区间为200次描述性配对图像bootstrap，未做多重比较校正；检测器已见源图像，held-out仅是探针划分。不能由单seed或特征探针直接宣称类别保护的因果机制。所选26轮仅经历首次25轮刷新，后续稳定性不解释更早权重。','',
        '## 独立下一项','',
        '既有源分析显示不同类别的域偏移方向不平行；C02/C01源探针及现有类别输入敏感性尚未支持拼接式条件保护类别。因此登记C06探索：以C02为直接对照，保留共享516→128主干及四维零输入，仅把共享128→2域输出改为按GT类别选择的四个128→2轻量输出。输出层初始化为同一C02输出层的四份拷贝，初始预测与特征梯度匹配；仅新增774个训练参数，共67208，约98.46%参数仍共享，不是四套独立判别器。原权重0.22017749279966878、更新频次、Online与训练协议保持。','',
        '源依据支持检验更明确的类别特定域方向，不证明新输出层一定改善检测。新方向不由未见AP选择，不等待C04优化频次或C05反馈启用时机结果；分别保留独立对照。C02配对Student/头的源跟踪诊断补充条件移除后的机制解释，不混用检测EMA特征。','',
        '所有旧产物保留。新诊断/训练采用独立目录和启动前GPU检查，仍保持100轮seed11、最低源验证检测loss选检测EMA、标准单视图七域与FAB原实现。']
    (ROOT/'完整结论.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion_analysis.json',dict(complete=True,epochs=100,selected_epoch=26,selected_refreshes=[25],images=9433,ap_delta_percentage_points=effects,source_paired_probe_bootstrap=200,new_gpu_jobs_for_analysis=0,unseen_ap_used_for_training_decision=False,conditional_concat_benefit_supported=False,next_independent_mechanism='C06 class-selected lightweight domain readout with shared trunk; direct C02 control'))
    print('C02_COMPLETION_ANALYZED',category,flush=True)


if __name__=='__main__':main()
