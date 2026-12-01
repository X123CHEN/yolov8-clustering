"""Evaluate fixed-membership center displacement using saved source features only."""
import csv
from pathlib import Path
import numpy as np
from common import ROOT,read,write,csv_write
from semantic_metrics import metrics,js


def targets(features,centers,temperature):
    d=np.stack([np.square(features-c).sum(1) for c in centers],1);z=-d/temperature;z-=z.max(1,keepdims=True);q=np.exp(z);q/=q.sum(1,keepdims=True)
    return q.astype(np.float32),d


def means(features,hard,indices):return np.stack([features[indices[hard[indices]==k]].mean(0) for k in [0,1]])


def main():
    cfg=read(ROOT/'diagnosis_config.json');assert not (ROOT/'target_construction.json').exists();run=Path(cfg['source_run']);features0=np.load(cfg['anchor_features']);split=read(cfg['image_split']);semantic=read(cfg['semantic_labels']);country=np.asarray(semantic['country_indices']);pattern=np.asarray(semantic['class_presence_patterns']);ids=read(cfg['cohort'])['sampled_image_indices'];n=len(country);assert n==12742 and features0.shape==(n,256)
    with np.load(cfg['anchor_targets']) as c:c0=c['centers'].copy();hard=c['hard'].copy();temperature=float(c['temperature']);anchor_q=c['soft'].copy()
    all_ids=np.arange(n);train=np.asarray(split['train']);base_means={name:means(features0,hard,index) for name,index in [('all_source',all_ids),('probe_train',train)]}
    assert np.array_equal(c0+(base_means['all_source']-base_means['all_source']),c0)
    def counts(h,w=None):return np.bincount((country*16+pattern)*2+h,weights=w,minlength=3*16*2).reshape(3,16,2)
    rows=[];changes=[];geometry=[]
    for epoch in cfg['epochs']:
        features=np.load(run/'domain_cache/assignment_updates'/f'epoch_{epoch:03d}_source_features.npy')
        with np.load(run/'domain_cache/assignment_updates'/f'epoch_{epoch:03d}.npz') as c:
            fixed=c['soft'].copy();assert np.array_equal(c['centers'],c0) and np.array_equal(c['hard'],hard) and float(c['temperature'])==temperature
        assert features.shape==features0.shape
        fits={}
        for fit,index in [('all_source',all_ids),('probe_train',train)]:
            centers=c0+(means(features,hard,index)-base_means[fit]);q,d=targets(features,centers,temperature);fits[fit]=(q,centers)
            np.savez_compressed(ROOT/f'epoch_{epoch:03d}_{fit}_targets.npz',centers=centers,anchor_centers=c0,soft=q,distances=d,temperature=temperature,reference_epoch=25,source_epoch=epoch)
        q=fits['all_source'][0];np.savez_compressed(ROOT/f'epoch_{epoch:03d}_gradient_targets.npz',image_indices=ids,cached_q=fixed[ids],transport_q=q[ids],anchor_q=anchor_q[ids])
        for fit,scope,index in [('all_source','all_source',all_ids),('probe_train','validation',np.asarray(split['validation'])),('probe_train','test',np.asarray(split['test']))]:
            q=fits[fit][0];qa=fixed.astype(np.float64);qb=q.astype(np.float64);ha=qa.argmax(1);hb=qb.argmax(1)
            mask=np.zeros(n,dtype=bool);mask[index]=True
            values_a=metrics(counts(ha,mask.astype(float)));values_b=metrics(counts(hb,mask.astype(float)))
            for name,values in [('fixed_centers',values_a),('transported_centers',values_b)]:rows.append(dict(source_epoch=epoch,fit=fit,evaluation_scope=scope,method=name,images=len(index),**values))
            rng=np.random.default_rng(11);boots={k:[] for k in values_a}
            for _ in range(200):
                w=np.zeros(n);w[index]=rng.multinomial(len(index),np.full(len(index),1/len(index)));a=metrics(counts(ha,w));b=metrics(counts(hb,w))
                for k in a:boots[k].append(b[k]-a[k])
            for k in values_a:
                lo,hi=np.quantile(boots[k],[.025,.975]);changes.append(dict(source_epoch=epoch,fit=fit,evaluation_scope=scope,metric=k,fixed=values_a[k],transported=values_b[k],delta=values_b[k]-values_a[k],ci_low=float(lo),ci_high=float(hi),bootstrap=200))
            geometry.append(dict(source_epoch=epoch,fit=fit,evaluation_scope=scope,images=len(index),mean_JS_from_fixed=float(js(qa[index],qb[index]).mean()),mean_JS_from_anchor_fixed=float(js(anchor_q[index].astype(np.float64),qa[index]).mean()),mean_JS_from_anchor_transported=float(js(anchor_q[index].astype(np.float64),qb[index]).mean()),argmax_change_from_fixed=float(np.mean(ha[index]!=hb[index])),fixed_entropy=float(-(qa[index]*np.log(np.maximum(qa[index],1e-30))).sum(1).mean()),transported_entropy=float(-(qb[index]*np.log(np.maximum(qb[index],1e-30))).sum(1).mean())))
    csv_write(ROOT/'semantic_summary.csv',rows);csv_write(ROOT/'paired_association_changes.csv',changes);csv_write(ROOT/'geometry_and_targets.csv',geometry)
    write(ROOT/'target_construction.json',dict(complete=True,source_only=True,source_epochs=cfg['epochs'],source_images=n,reference_epoch=25,reference_formula_exactly_reproduces_anchor_centers=True,no_Kmeans_refit=True,no_country_or_class_labels_fitted=True,full_source_fit='primary fixed formula',probe_train_fit='held-out source validation sensitivity only; not formula selection',new_model_forward_passes=0,new_GPU_jobs=0,optimizer_updates=0,formal_targets_changed=False,seed=11,bootstrap=200))
    print('CENTER_TRANSPORT_TARGETS_COMPLETE',flush=True)


if __name__=='__main__':main()
