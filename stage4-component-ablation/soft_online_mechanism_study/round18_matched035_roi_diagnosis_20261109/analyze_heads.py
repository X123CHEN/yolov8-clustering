"""Match pre-onset states, then cross replay paired epoch035 source ROI heads."""
import gc,json,sys
from pathlib import Path
import numpy as np
import torch
from common import ROOT,read,write,csv_write


def equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def main():
    torch.set_num_threads(2);cfg=read(ROOT/'diagnosis_config.json');configs={tag:read(ROOT/tag/'diagnosis_config.json') for tag in cfg['experiments']}
    states={tag:torch.load(Path(c['evaluated_run'])/'refresh_snapshots/epoch_025_before.pt',map_location='cpu') for tag,c in configs.items()}
    checks={key:equal(states['C05'][key],states['C07'][key]) for key in ['model','ema','conditional_head','conditional_optimizer','torch_rng','cuda_rng','numpy_rng','python_rng','latent_domain','global_step']}
    write(ROOT/'preonset_matching.json',dict(complete=True,epoch=25,source_only=True,checks=checks,baseline_reusable=all(checks.values())))
    assert all(checks.values()),checks
    del states;gc.collect()
    base=Path(cfg['baseline_cache']);folders={'F25':base,'F35_C05':ROOT/'C05/refresh035_before','F35_C07':ROOT/'C07/refresh035_before'}
    index=read(base/'roi_index.json');owners=np.asarray([r['image_index'] for r in index]);classes=np.asarray([r['category'] for r in index]);counts=np.bincount(owners,minlength=12742)
    test=np.asarray(read(ROOT/'C05/image_split.json')['test']);q=np.load(folders['F35_C05']/'actual_soft_targets.npy').astype(np.float64)
    assert np.array_equal(q,np.load(folders['F35_C07']/'actual_soft_targets.npy'))
    for f in folders.values():assert read(f/'roi_index.json')==index
    sys.path.insert(0,configs['C05']['source_snapshot']);from new_experiments.component_ablation.class_conditional import ConditionalROIDiscriminator
    heads={}
    for name,p in [('H25',base),('H35_C05',folders['F35_C05']),('H35_C07',folders['F35_C07'])]:
        head=ConditionalROIDiscriminator().eval();head.load_state_dict(torch.load(p/'roi_head.pt',map_location='cpu'));heads[name]=head
    ce_image={};rows=[];rng=np.random.default_rng(11);boots=rng.integers(0,len(test),size=(200,len(test)))
    def interval(x):return np.quantile(x[boots].mean(1),[.025,.975]).tolist()
    for fname,p in folders.items():
        f=np.load(p/'roi_feat3.npy',mmap_mode='r')
        for hname,head in heads.items():
            chunks=[]
            with torch.inference_mode():
                for start in range(0,len(owners),4096):chunks.append(head(torch.from_numpy(np.array(f[start:start+4096],copy=True)),torch.from_numpy(classes[start:start+4096]),0.).softmax(1).numpy())
            pred=np.concatenate(chunks).astype(np.float64);loss=-(q[owners]*np.log(pred.clip(1e-30))).sum(1)
            values=np.bincount(owners,weights=loss/counts[owners],minlength=12742)[test];ce_image[fname+'_'+hname]=values;ci=interval(values)
            rows.append(dict(feature=fname,head=hname,ce=float(values.mean()),ce_ci_low=ci[0],ce_ci_high=ci[1]))
    csv_write(ROOT/'cross_head_feature_ce.csv',rows)
    comparisons=[('own_head_C07_minus_C05','F35_C05_H35_C05','F35_C07_H35_C07')]
    for tag in ['C05','C07']:
        comparisons.extend([(tag+'_feature_change_fixed_H25','F25_H25','F35_'+tag+'_H25'),(tag+'_head_update_fixed_F35','F35_'+tag+'_H25','F35_'+tag+'_H35_'+tag)])
    effects=[]
    for name,b,a in comparisons:
        v=ce_image[a]-ce_image[b];ci=interval(v);effects.append(dict(comparison=name,delta_ce=float(v.mean()),ci_low=ci[0],ci_high=ci[1]))
    csv_write(ROOT/'paired_ce_effects.csv',effects)
    tracking=[]
    for tag,p in [('C05',folders['F35_C05']),('C07',folders['F35_C07'])]:
        r=read(p/'head_tracking/completion.json');assert r['complete'] and r['student_updates']==0
        assert np.isclose(r['original_test_ce'],ce_image['F35_'+tag+'_H35_'+tag].mean())
        tracking.append(dict(experiment=tag,epoch=35,**{k:r[k] for k in ['original_test_ce','class_prior_test_ce','adapted_test_ce','adapted_minus_original','adapted_within_class_shuffle_ce_delta']}))
    csv_write(ROOT/'head_tracking_comparison.csv',tracking)
    np.savez(ROOT/'per_image_cross_ce.npz',image_indices=test,**ce_image)
    write(ROOT/'head_analysis_complete.json',dict(complete=True,source_only=True,epoch=35,target_epoch=25,targets_exactly_equal=True,baseline25_cache_reused=True,student_updates=0,effects=effects))
    print('MATCHED035_HEAD_ANALYSIS_COMPLETE',effects,flush=True)


if __name__=='__main__':main()
