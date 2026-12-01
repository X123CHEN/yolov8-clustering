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
