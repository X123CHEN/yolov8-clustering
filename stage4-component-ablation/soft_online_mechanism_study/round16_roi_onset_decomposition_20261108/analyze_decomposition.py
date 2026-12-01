"""Fixed-source feature/head/target cross replay around C05 adversarial onset."""
from pathlib import Path
import sys
import numpy as np
import torch
from common import ROOT,read,write,csv_write


def main():
    torch.set_num_threads(2)
    cfg=read(ROOT/'diagnosis_config.json');run=Path(cfg['evaluated_run'])
    folders={'F25':ROOT/'refresh025_before','F29':Path(cfg['reuse_selected_best'])}
    for folder in folders.values():assert read(folder/'completion.json')['complete']
    index=read(folders['F25']/'roi_index.json');assert index==read(folders['F29']/'roi_index.json')
    owners=np.asarray([r['image_index'] for r in index]);classes=np.asarray([r['category'] for r in index])
    counts=np.bincount(owners,minlength=12742);roi_weights=1/counts[owners]
    split=read(ROOT/'image_split.json');test=np.asarray(split['test']);train_mask=np.isin(owners,split['train'])
    assert len(test)==2549 and len(index)==27475
    features={k:np.load(p/'roi_feat3.npy',mmap_mode='r') for k,p in folders.items()}
    targets={'q0':np.load(folders['F25']/'actual_soft_targets.npy').astype(np.float64),
             'q25':np.load(folders['F29']/'actual_soft_targets.npy').astype(np.float64)}
    assert read(folders['F25']/'completion.json')['checkpoint_epoch']==25
    assert read(folders['F29']/'completion.json')['checkpoint_epoch']==29
    assert read(folders['F25']/'completion.json')['last_refresh_epoch']==0
    assert read(folders['F29']/'completion.json')['last_refresh_epoch']==25
    for name,epoch in [('q0',0),('q25',25)]:
        with np.load(run/'domain_cache'/f'epoch_{epoch:03d}.npz') as cache:assert np.array_equal(targets[name],cache['soft'])
    sys.path.insert(0,cfg['source_snapshot'])
    from new_experiments.component_ablation.class_conditional import ConditionalROIDiscriminator
    heads={}
    for tag,folder in [('H25',folders['F25']),('H29',folders['F29'])]:
        head=ConditionalROIDiscriminator().eval();head.load_state_dict(torch.load(folder/'roi_head.pt',map_location='cpu'),strict=True);heads[tag]=head
    rng=np.random.default_rng(11);bootstrap=rng.integers(0,len(test),size=(200,len(test)))
    def ci(x):return np.quantile(x[bootstrap].mean(1),[.025,.975]).tolist()
    def images(values):return np.bincount(owners,weights=values*roi_weights,minlength=12742)[test]
    prior_rows=[];prior_values={};priors={}
    for name,q in targets.items():
        prior=np.stack([np.average(q[owners[train_mask&(classes==c)]],axis=0,weights=roi_weights[train_mask&(classes==c)]) for c in range(4)])
        prior/=prior.sum(1,keepdims=True);priors[name]=prior.tolist()
        values=images(-(q[owners]*np.log(prior[classes].clip(1e-30))).sum(1));prior_values[name]=values
        entropy=np.where(counts[test]>0,-(q[test]*np.log(q[test].clip(1e-30))).sum(1),0.).mean()
        prior_rows.append(dict(target=name,test_images=len(test),class_prior_ce=float(values.mean()),target_entropy=float(entropy)))
    write(ROOT/'fitted_priors.json',dict(fit_split='probe-train',weighting='inverse valid ROIs per image',priors=priors))
    csv_write(ROOT/'target_prior_comparison.csv',prior_rows)
    table=[];image_ce={}
    for feature_tag,feature in features.items():
        for head_tag,head in heads.items():
            output=[]
            with torch.inference_mode():
                for start in range(0,len(owners),4096):
                    x=torch.from_numpy(np.array(feature[start:start+4096],copy=True));c=torch.from_numpy(classes[start:start+4096])
                    output.append(head(x,c,0.).softmax(1).numpy())
            predictions=np.concatenate(output).astype(np.float64)
            np.save(ROOT/f'{feature_tag}_{head_tag}_probabilities.npy',predictions)
            for q_tag,q in targets.items():
                values=images(-(q[owners]*np.log(predictions.clip(1e-30))).sum(1));image_ce[(feature_tag,head_tag,q_tag)]=values
                interval=ci(values);gap=values-prior_values[q_tag];gap_interval=ci(gap)
                table.append(dict(feature=feature_tag,head=head_tag,target=q_tag,ce=float(values.mean()),ce_ci_low=interval[0],ce_ci_high=interval[1],
                    ce_minus_class_prior=float(gap.mean()),prior_gap_ci_low=gap_interval[0],prior_gap_ci_high=gap_interval[1],test_images=len(test)))
    selected=read(Path(cfg['reuse_selected_best'])/'head_tracking/completion.json')
    assert np.isclose(image_ce['F29','H29','q25'].mean(),selected['original_test_ce'],atol=1e-10)
    paths=[('target_change_F25_H25',('F25','H25','q0'),('F25','H25','q25')),
        ('feature_change_fixed_H25_q25',('F25','H25','q25'),('F29','H25','q25')),
        ('head_change_fixed_F29_q25',('F29','H25','q25'),('F29','H29','q25')),
        ('head_change_fixed_F25_q25',('F25','H25','q25'),('F25','H29','q25')),
        ('feature_change_fixed_H29_q25',('F25','H29','q25'),('F29','H29','q25')),
        ('total_actual_path',('F25','H25','q0'),('F29','H29','q25'))]
    effects=[]
    for label,before,after in paths:
        delta=image_ce[after]-image_ce[before];interval=ci(delta)
        effects.append(dict(effect=label,delta_ce=float(delta.mean()),delta_ci_low=interval[0],delta_ci_high=interval[1]))
    assert np.isclose(sum(r['delta_ce'] for r in effects[:3]),effects[-1]['delta_ce'],atol=1e-12)
    csv_write(ROOT/'cross_replay.csv',table);csv_write(ROOT/'paired_decomposition.csv',effects)
    np.savez(ROOT/'per_image_ce.npz',test_images=test,**{'_'.join(k):v for k,v in image_ce.items()})
    lines=['# C05启用边界源分解','',
        'F25为第25轮刷新前Student，H25为配对ROI头，q0为原目标；F29/H29为源验证所选29轮配对状态，q25为首次刷新目标。仅新增F25提取，复用F29已有缓存。相同源ROI与2549张probe-test图像、eval/no augmentation；无优化更新。','',
        '|表示|头|目标|CE|CE减类别先验|','|---|---|---|---|---|']
    for r in table:lines.append(f"|{r['feature']}|{r['head']}|{r['target']}|{r['ce']:.6f}|{r['ce_minus_class_prior']:+.6f}|")
    lines+=['','|固定配对改动|CE变化|图像bootstrap95%区间|','|---|---|---|']
    for r in effects:lines.append(f"|{r['effect']}|{r['delta_ce']:+.6f}|[{r['delta_ci_low']:+.6f},{r['delta_ci_high']:+.6f}]|")
    lines+=['','顺序分解先换目标，再换表示，最后换头；另一顺序同时报告。固定交叉重放可定位CE差异，但表示与头都来自同一实际训练，不能将其解释为独立训练干预的因果效果。检测器已见源图像，probe-test不是未见域。不同目标CE受目标熵影响，不能把绝对CE直接当作对齐质量或检测收益。未见AP未用于诊断或下一步参数选择。']
    (ROOT/'诊断结果.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion.json',dict(complete=True,source_only=True,student_updates=0,head_updates=0,source_images=12742,source_rois=27475,test_images=2549,bootstrap_repeats=200,unseen_used=False,selected_cache_reused=True,effects=effects,report=str(ROOT/'诊断结果.md')))
    print('C05_ONSET_DECOMPOSITION_COMPLETE',effects,flush=True)


if __name__=='__main__':main()
