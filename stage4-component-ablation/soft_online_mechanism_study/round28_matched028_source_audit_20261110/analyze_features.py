"""Image-grouped frozen-feature linear probes and conditional distributions."""
import argparse
import json
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

from common import ROOT, PROJECT, CLASSES, experiments, read, write, csv_write


def cm_metrics(cm):
    tp=np.diag(cm)
    recall=tp/np.maximum(cm.sum(1),1)
    f1=2*tp/np.maximum(cm.sum(1)+cm.sum(0),1)
    return float(f1.mean()),float(recall.mean())


def grouped_metrics(y,pred,images,classes,rng):
    cm=confusion_matrix(y,pred,labels=list(range(classes)))
    unique,inverse=np.unique(images,return_inverse=True)
    by_image=np.zeros((len(unique),classes*classes),dtype=np.int64)
    np.add.at(by_image,(inverse,y*classes+pred),1)
    boot=[]
    for _ in range(200):
        weights=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)))
        boot.append(cm_metrics((weights@by_image).reshape(classes,classes)))
    return dict(macro_f1=float(f1_score(y,pred,labels=list(range(classes)),average='macro',zero_division=0)),
        balanced_accuracy=float(balanced_accuracy_score(y,pred)),
        macro_f1_ci_low=float(np.quantile(np.array(boot)[:,0],.025)),
        macro_f1_ci_high=float(np.quantile(np.array(boot)[:,0],.975)),
        balanced_accuracy_ci_low=float(np.quantile(np.array(boot)[:,1],.025)),
        balanced_accuracy_ci_high=float(np.quantile(np.array(boot)[:,1],.975)),
        confusion_matrix=cm.tolist(),samples=len(y),images=len(unique),
        true_class_counts=np.bincount(y,minlength=classes).tolist())


def run_probe(x,y,image_ids,masks,out,name,classes,rng):
    train,val,test=masks
    assert len(set(image_ids[train]) & set(image_ids[test]))==0
    assert set(y[train])==set(range(classes)) and set(y[test])==set(range(classes))
    model=LogisticRegression(C=1.,class_weight='balanced',max_iter=1000,solver='lbfgs',random_state=11)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(x[train],y[train])
    converged=not any(issubclass(w.category,ConvergenceWarning) for w in caught)
    if not converged:
        raise RuntimeError(f'{name}: linear probe did not converge; no test-driven hyperparameter change allowed')
    np.savez_compressed(out/f'{name}_model.npz',coef=model.coef_,intercept=model.intercept_,classes=model.classes_)
    results=[]
    for split,mask in [('validation',val),('test',test)]:
        pred=model.predict(x[mask])
        scores=grouped_metrics(y[mask],pred,image_ids[mask],classes,rng)
        write(out/f'{name}_{split}.json',dict(probe=name,split=split,**scores,
            C=1.,class_weight='balanced',max_iter=1000,iterations=model.n_iter_.tolist(),converged=converged,
            checkpoint_scope='features from detector trained on source training set; held-out probe images only'))
        np.savez_compressed(out/f'{name}_{split}_predictions.npz',truth=y[mask],prediction=pred,image_index=image_ids[mask])
        results.append(dict(probe=name,split=split,**{k:v for k,v in scores.items() if k not in ['confusion_matrix','true_class_counts']}))
    return results


def conditional_distribution(x,labels,domain,image_ids,masks,rng):
    rows=[]
    train,_,test=masks
    for cls in range(4):
        tr=train & (labels==cls);te=test & (labels==cls)
        a,b=x[tr & (domain==0)],x[tr & (domain==1)]
        direction=b.mean(0)-a.mean(0)
        direction/=max(np.linalg.norm(direction),1e-30)
        score=x@direction
        edges=np.linspace(float(score[tr].min()),float(score[tr].max()),33)
        edges[0],edges[-1]=-np.inf,np.inf
        values=score[te];d=domain[te];ids=image_ids[te]
        ca,cb=x[te & (domain==0)],x[te & (domain==1)]
        h0=np.histogram(values[d==0],bins=edges)[0].astype(float)
        h1=np.histogram(values[d==1],bins=edges)[0].astype(float)
        h0/=h0.sum();h1/=h1.sum()
        unique,inv=np.unique(ids,return_inverse=True)
        sums=np.zeros((len(unique),2));squares=sums.copy();counts=sums.copy()
        np.add.at(sums,(inv,d),values);np.add.at(squares,(inv,d),values**2);np.add.at(counts,(inv,d),1)
        def effect(w):
            n=w@counts;mu=(w@sums)/np.maximum(n,1)
            var=(w@squares)/np.maximum(n,1)-mu**2
            return float((mu[1]-mu[0])/np.sqrt(max(float(var.mean()),1e-30)))
        base=effect(np.ones(len(unique)))
        boot=[]
        for _ in range(200):
            weights=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)))
            boot.append(effect(weights))
        rows.append(dict(disease=CLASSES[cls],test_instances_cluster0=len(ca),test_instances_cluster1=len(cb),
            test_images=len(unique),train_instances_cluster0=len(a),train_instances_cluster1=len(b),
            centroid_rms_distance=float(np.linalg.norm(ca.mean(0)-cb.mean(0))/np.sqrt(x.shape[1])),
            projected_standardized_mean_difference=base,
            projected_smd_ci_low=float(np.quantile(boot,.025)),projected_smd_ci_high=float(np.quantile(boot,.975)),
            projected_histogram_overlap=float(np.minimum(h0,h1).sum()),
            projected_bhattacharyya=float(np.sqrt(h0*h1).sum()),
            projection_fit='same class training split centroid difference; no test fit',
            bootstrap='200 image-group multinomial resamples'))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',required=True)
    args=parser.parse_args()
    tag=args.experiment
    folder=experiments()[tag]
    feat=ROOT/'features'/tag
    done=read(feat/'completion.json')
    roi=read(feat/'roi_index.json')
    roi_ids=np.array([r['image_index'] for r in roi])
    classes=np.array([r['category'] for r in roi])
    split=read(ROOT/'image_split.json')
    image_masks=[np.isin(np.arange(12742),split[k]) for k in ['train','validation','test']]
    roi_masks=[m[roi_ids] for m in image_masks]
    caches=sorted((folder/'domain_cache').glob('epoch_*.npz'))
    best=done['epoch']
    if caches:
        active=max(p for p in caches if int(p.stem.split('_')[1])<best)
        with np.load(caches[0]) as c: initial=c['hard'].copy()
        with np.load(active) as c: own=c['hard'].copy()
        assignment=sorted((folder/'domain_cache/assignment_updates').glob('epoch_*.npz'))
        eligible=[p for p in assignment if int(p.stem.split('_')[1]) < done['epoch']]
        if eligible and int(eligible[-1].stem.split('_')[1]) > int(active.stem.split('_')[1]):
            with np.load(eligible[-1]) as c: own=c['assignment_hard'].copy()
            active=eligible[-1]
    else:
        # Hard Fixed runs use initial owners directly and do not create a cache.
        import csv
        label_path=PROJECT/'stage0-latent_domain_analysis/results/final_cluster_labels.csv'
        owners={r['image_path']:int(r['latent_domain']) for r in csv.DictReader(label_path.open())}
        initial=np.array([owners[p] for p in read(ROOT/'image_index.json')])
        own=initial.copy();active=label_path
        assert read(folder/'run_config.json')['center_update']=='fixed'
    if (own!=initial).mean() > (1-own!=initial).mean(): own=1-own
    rng=np.random.default_rng(11)
    output=ROOT/'results/probes'/tag;output.mkdir(parents=True,exist_ok=True)
    summaries=[];distributions=[];separability=[]
    for layer in [2,3]:
        image_raw=np.load(feat/f'image_feat{layer}.npy')
        roi_raw=np.load(feat/f'roi_feat{layer}.npy')
        image_scaler=StandardScaler().fit(image_raw[image_masks[0]])
        roi_scaler=StandardScaler().fit(roi_raw[roi_masks[0]])
        ximg=image_scaler.transform(image_raw);xroi=roi_scaler.transform(roi_raw)
        np.savez_compressed(output/f'feat{layer}_train_scalers.npz',image_mean=image_scaler.mean_,image_scale=image_scaler.scale_,
            roi_mean=roi_scaler.mean_,roi_scale=roi_scaler.scale_)
        definitions=[('roi_category',xroi,classes,roi_ids,roi_masks,4),
            ('image_initial_domain',ximg,initial,np.arange(12742),image_masks,2),
            ('roi_initial_domain',xroi,initial[roi_ids],roi_ids,roi_masks,2)]
        if not np.array_equal(initial,own):
            definitions.extend([('image_own_domain',ximg,own,np.arange(12742),image_masks,2),
                ('roi_own_domain',xroi,own[roi_ids],roi_ids,roi_masks,2)])
        for c in range(4):
            definitions.append((f'roi_own_domain_given_{CLASSES[c]}',xroi,own[roi_ids],roi_ids,
                [m & (classes==c) for m in roi_masks],2))
        for name,x,y,ids,masks,nclasses in definitions:
            print(tag,'feat',layer,name,flush=True)
            result=run_probe(x,y,ids,masks,output,f'feat{layer}_{name}',nclasses,rng)
            summaries.extend([dict(experiment=tag,feature_layer=layer,**row) for row in result])
        dist=conditional_distribution(xroi,classes,own[roi_ids],roi_ids,roi_masks,rng)
        distributions.extend([dict(experiment=tag,feature_layer=layer,target_cache=active.name,**r) for r in dist])
        # Per-cluster category probes preserve the same image split and fixed capacity.
        for k in range(2):
            masks=[m & (own[roi_ids]==k) for m in roi_masks]
            result=run_probe(xroi,classes,roi_ids,masks,output,f'feat{layer}_roi_category_cluster{k}',4,rng)
            summaries.extend([dict(experiment=tag,feature_layer=layer,**row) for row in result])
            train_centroids=[xroi[masks[0] & (classes==c)].mean(0) for c in range(4)]
            for c in range(4):
                for d in range(c+1,4):
                    separability.append(dict(experiment=tag,feature_layer=layer,cluster=k,class_a=CLASSES[c],class_b=CLASSES[d],
                        train_centroid_rms_distance=float(np.linalg.norm(train_centroids[c]-train_centroids[d])/np.sqrt(xroi.shape[1])),
                        train_instances_a=int((masks[0] & (classes==c)).sum()),train_instances_b=int((masks[0] & (classes==d)).sum())))
    csv_write(output/'summary.csv',summaries)
    csv_write(output/'conditional_distributions.csv',distributions)
    csv_write(output/'within_cluster_class_distances.csv',separability)
    write(output/'completion.json',dict(experiment=tag,features=str(feat),feature_checkpoint=done['weights'],
        selected_epoch=best,target_cache=str(active),source_images=12742,roi_instances=len(roi),
        image_split=str(ROOT/'image_split.json'),probe_C=1.,max_iter=1000,seed=11,
        scaler_fit='train only',probe_split='image-grouped source training 60/20/20',
        bootstrap_repeats=200,source_only=True))
    print('COMPLETE',tag,'linear probes and conditional distributions',flush=True)


if __name__=='__main__': main()
