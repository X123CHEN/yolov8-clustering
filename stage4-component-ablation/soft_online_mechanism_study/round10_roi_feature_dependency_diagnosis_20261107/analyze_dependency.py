"""Measure within-class source-feature dependence of paired frozen ROI heads."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from common import ROOT,read,write,csv_write


def mean_image(values,owners,counts,image_ids):
    return np.bincount(owners,weights=values/counts[owners],minlength=len(counts))[image_ids]


def interval(values,bootstrap):
    means=values[bootstrap].mean(1)
    return [float(x) for x in np.quantile(means,[.025,.975])]


def predict(head,features,classes):
    pieces=[]
    with torch.inference_mode():
        for start in range(0,len(classes),4096):
            pieces.append(head(torch.from_numpy(np.asarray(features[start:start+4096]).copy()),
                torch.from_numpy(classes[start:start+4096]),0.).softmax(1).numpy())
    return np.concatenate(pieces).astype(np.float64)


def ce(q,p):
    return -(q*np.log(np.maximum(p,1e-30))).sum(1)


def js(a,b):
    midpoint=(a+b)/2
    return np.maximum(0.,.5*((a*np.log(np.maximum(a,1e-30)/midpoint)).sum(1)+
                              (b*np.log(np.maximum(b,1e-30)/midpoint)).sum(1)))


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
        ['| '+' | '.join(map(str,r))+' |' for r in rows])


def main():
    torch.set_num_threads(2)
    config=read(ROOT/'diagnosis_config.json');study=Path(config['C01_study']);run=Path(config['C01_run'])
    sys.path.insert(0,config['source_snapshot'])
    from new_experiments.component_ablation.class_conditional import ConditionalROIDiscriminator
    anchors=list(config['anchors']);first=ROOT/anchors[0]
    roi_index=read(first/'roi_index.json');split=read(ROOT/'image_split.json')
    classes=np.asarray([r['category'] for r in roi_index],dtype=np.int64)
    owners=np.asarray([r['image_index'] for r in roi_index],dtype=np.int64)
    countries=np.asarray(read(first/'image_countries.json'))
    counts=np.bincount(owners,minlength=12742)
    train_images=np.asarray(split['train'],dtype=np.int64);test_images=np.asarray(split['test'],dtype=np.int64)
    train_mask=np.isin(owners,train_images);test_ids=np.where(np.isin(owners,test_images))[0]
    test_owners=owners[test_ids];test_classes=classes[test_ids]
    weights=1./counts[owners]
    targets={}
    for name,epoch in [('initial_q0',0),('first_refresh_q25',25)]:
        with np.load(run/'domain_cache'/f'epoch_{epoch:03d}.npz') as cache:targets[name]=cache['soft'].astype(np.float64)
    # Reuse identical image bootstrap and permutations for both frozen states and targets.
    rng=np.random.default_rng(config['seed'])
    bootstrap=rng.integers(0,len(test_images),size=(config['bootstrap_repeats'],len(test_images)))
    permutations={};permutation_rows=[];group_rows=[]
    for mode in ['within_class','within_class_country']:
        keys=np.asarray([str(c) if mode=='within_class' else str(c)+'|'+countries[i]
                         for c,i in zip(test_classes,test_owners)])
        groups=[np.where(keys==key)[0] for key in np.unique(keys)]
        for key,group in zip(np.unique(keys),groups):group_rows.append(dict(mode=mode,group=str(key),rois=len(group),images=len(np.unique(test_owners[group]))))
        permutations[mode]=[]
        for repeat in range(config['permutations']):
            indices=np.arange(len(test_ids))
            for group in groups:indices[group]=rng.permutation(group)
            assert np.array_equal(test_classes[indices],test_classes)
            if mode=='within_class_country':assert np.array_equal(countries[test_owners[indices]],countries[test_owners])
            permutations[mode].append(indices)
        permutations[mode]=np.asarray(permutations[mode])
    np.savez_compressed(ROOT/'permutation_indices.npz',test_roi_indices=test_ids,**permutations)
    csv_write(ROOT/'permutation_group_sizes.csv',group_rows)
    priors={}
    for target,q in targets.items():
        global_prior=np.average(q[owners[train_mask]],axis=0,weights=weights[train_mask]);global_prior/=global_prior.sum()
        by_class=np.stack([np.average(q[owners[train_mask&(classes==c)]],axis=0,weights=weights[train_mask&(classes==c)]) for c in range(4)])
        by_class/=by_class.sum(1,keepdims=True)
        priors[target]=dict(global_prior=global_prior.tolist(),class_prior=by_class.tolist())
    write(ROOT/'fitted_priors.json',dict(fitted_image_split='train',train_images=len(train_images),priors=priors,
        weighting='each valid ROI gets 1 / valid ROI count in its image'))
    summaries=[];image_rows=[];actual_rows=[]
    for anchor in anchors:
        folder=ROOT/anchor;done=read(folder/'completion.json')
        assert done['complete'] and done['source_only'] and done['images']==12742 and done['rois']==27475
        assert read(folder/'feature_definition_verification.json')['passed']
        assert read(folder/'roi_index.json')==roi_index
        assert read(folder/'image_countries.json')==countries.tolist()
        actual_name='initial_q0' if anchor=='refresh025_before' else 'first_refresh_q25'
        assert np.array_equal(np.load(folder/'actual_soft_targets.npy').astype(np.float64),targets[actual_name])
        features=np.load(folder/'roi_feat3.npy',mmap_mode='r')
        head=ConditionalROIDiscriminator().eval();head.load_state_dict(torch.load(folder/'roi_head.pt',map_location='cpu'),strict=True)
        original=predict(head,features,classes)[test_ids]
        np.save(folder/'test_original_probabilities.npy',original.astype(np.float32))
        shuffled={mode:np.stack([predict(head,features[test_ids[indices]],test_classes) for indices in indices_all])
                  for mode,indices_all in permutations.items()}
        np.savez_compressed(folder/'test_counterfactual_probabilities.npz',**{mode:p.astype(np.float32) for mode,p in shuffled.items()})
        for target,qall in targets.items():
            q=qall[test_owners]
            per_image={'original':mean_image(ce(q,original),test_owners,counts,test_images)}
            entropy=mean_image(ce(q,q),test_owners,counts,test_images)
            prior=priors[target]
            per_image['global_prior']=mean_image(ce(q,np.tile(prior['global_prior'],(len(q),1))),test_owners,counts,test_images)
            per_image['class_prior']=mean_image(ce(q,np.asarray(prior['class_prior'])[test_classes]),test_owners,counts,test_images)
            extra={}
            for mode,predictions in shuffled.items():
                values=[];flips=[];divergences=[]
                for repeat,(indices,p) in enumerate(zip(permutations[mode],predictions)):
                    losses=mean_image(ce(q,p),test_owners,counts,test_images)
                    flip=mean_image((p.argmax(1)!=original.argmax(1)).astype(float),test_owners,counts,test_images)
                    divergence=mean_image(js(original,p),test_owners,counts,test_images)
                    values.append(losses);flips.append(flip);divergences.append(divergence)
                    permutation_rows.append(dict(anchor=anchor,target=target,mode=mode,repeat=repeat,
                        ce_mean=float(losses.mean()),ce_minus_original=float((losses-per_image['original']).mean()),
                        prediction_flip_image_mean=float(flip.mean()),prediction_js_image_mean=float(divergence.mean()),
                        same_image_partner_roi_fraction=float(np.mean(test_owners[indices]==test_owners))))
                per_image[mode]=np.mean(values,axis=0)
                extra[mode]=dict(prediction_flip_image_mean=float(np.mean(flips)),prediction_js_image_mean=float(np.mean(divergences)),
                    permutation_ce_delta_min=float(np.min(np.mean(values,axis=1)-per_image['original'].mean())),
                    permutation_ce_delta_max=float(np.max(np.mean(values,axis=1)-per_image['original'].mean())))
            for method,values in per_image.items():
                delta=values-per_image['original'];ci=interval(delta,bootstrap)
                row=dict(anchor=anchor,checkpoint_epoch=done['checkpoint_epoch'],target=target,actual_target=(target==actual_name),
                    method=method,ce_image_mean=float(values.mean()),excess_ce_over_target_entropy=float((values-entropy).mean()),
                    ce_minus_original=float(delta.mean()),delta_ci_low=ci[0],delta_ci_high=ci[1],
                    prediction_flip_image_mean=extra.get(method,{}).get('prediction_flip_image_mean',0.),
                    prediction_js_image_mean=extra.get(method,{}).get('prediction_js_image_mean',0.))
                summaries.append(row)
                if target==actual_name:actual_rows.append(row)
            for j,image_id in enumerate(test_images):
                image_rows.append(dict(anchor=anchor,target=target,image_index=int(image_id),country=str(countries[image_id]),
                    valid_rois=int(counts[image_id]),**{f'ce_{name}':float(values[j]) for name,values in per_image.items()}))
        print('ROI_DEPENDENCY_ANALYZED',anchor,flush=True)
    csv_write(ROOT/'summary.csv',summaries);csv_write(ROOT/'permutation_summary.csv',permutation_rows)
    csv_write(ROOT/'per_image_ce.csv',image_rows)
    lines=['# ROI域头同类别特征依赖诊断','',
        '两个状态均使用已保存的配对Student/ROI头，源训练12742张、27475个有效GT ROI。固定按图像划分，先验仅在train拟合；表中在2549张probe-test源图像上按每图ROI均值统计CE。头训练见过这些图像，此处不是头的未见泛化测试。', '',
        '下表使用各状态自己的实际目标：刷新前q0、所选轮次q25。差值为该方法CE减原头CE；正值表示原头更好。置换均值固定20次，区间是固定置换平均后的200次图像bootstrap。', '',
        table(['状态','目标','方法','CE/nat','CE差','差值95%区间','预测JS'],[[r['anchor'],r['target'],r['method'],f"{r['ce_image_mean']:.6f}",f"{r['ce_minus_original']:+.6f}",f"[{r['delta_ci_low']:+.6f},{r['delta_ci_high']:+.6f}]",f"{r['prediction_js_image_mean']:.6f}"] for r in actual_rows]),'',
        '## 观察与解释','']
    for anchor in anchors:
        row=next(r for r in actual_rows if r['anchor']==anchor and r['method']=='within_class')
        lines.append(f"{anchor}同类别内置换的CE差为{row['ce_minus_original']:+.6f} nat，图像bootstrap95%区间[{row['delta_ci_low']:+.6f},{row['delta_ci_high']:+.6f}]。"+
            ('置换增加目标CE，支持头利用与软域目标相关的类内特征，类别先验不能解释全部监督关联。' if row['delta_ci_low']>0 else
             '该口径未提供置换显著增加目标CE的证据，不能仅由此断言头只靠类别先验；还需结合先验基线、校准和目标适用性。'))
    lines+=['','两状态交叉使用q0/q25的全部结果见summary.csv，以分开观察即时目标变化与状态变化。每次置换、同图伙伴比例、国家限制和逐图CE均保存。', '',
        '## 限制与接续','',
        '真实ROI特征的组内置换改变特征与图像目标的配对；这是冻结头的依赖诊断，不是可部署方法或从头训练对照。国家是采集条件代理，不是域真值。两个时点间同时发生正常检测训练，不能将变化全部归因首次刷新。CE或域判别差异不等于检测收益，也不能证明类别保护。', '',
        '本批不依据未见AP选择方案，未改C02/C03训练或FAB。新训练需单独登记明确假设、直接对照与固定配置；依赖C02/C03结果的组合仍等待其源训练/验证证据。']
    (ROOT/'诊断结果.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'completion.json',dict(complete=True,source_only=True,unseen_used=False,training_updates=0,
        anchors=anchors,images_per_anchor=12742,rois_per_anchor=27475,test_images=len(test_images),
        test_rois=len(test_ids),permutations=config['permutations'],image_bootstrap=config['bootstrap_repeats'],
        detection_ap_read=False,prior_fit_split='train',head_seen_all_source_images=True,report=str(ROOT/'诊断结果.md')))
    print('ROI_DEPENDENCY_COMPLETE',flush=True)


if __name__=='__main__':main()
