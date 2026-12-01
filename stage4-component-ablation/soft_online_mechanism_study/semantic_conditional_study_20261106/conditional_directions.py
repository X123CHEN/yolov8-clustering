"""Image-bootstrap class-specific domain-shift directions on held-out ROIs."""
import csv

import numpy as np

from common import ROOT, CLASSES, experiments, read, write, csv_write


def main():
    result=[]
    for tag in ['T02','M04']:
        feat=ROOT/'features'/tag
        roi=read(feat/'roi_index.json')
        ids=np.array([r['image_index'] for r in roi]);labels=np.array([r['category'] for r in roi])
        split=read(ROOT/'image_split.json')
        cache=read(ROOT/'results/probes'/tag/'completion.json')['target_cache']
        with np.load(cache) as a: hard=a['hard'].copy()
        with np.load(ROOT/'results/probes'/tag/'feat3_train_scalers.npz') as s:
            x=(np.load(feat/'roi_feat3.npy')-s['roi_mean'])/s['roi_scale']
        mask=np.isin(ids,split['test']);x=x[mask];labels=labels[mask];ids=ids[mask]
        domain=hard[ids]
        unique,inverse=np.unique(ids,return_inverse=True)
        rng=np.random.default_rng(11)
        weights=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=200).astype(float)
        deltas=[];boot_deltas=[]
        for c in range(4):
            means=[];boot_means=[]
            for k in range(2):
                use=(labels==c)&(domain==k)
                sums=np.zeros((len(unique),x.shape[1]));counts=np.zeros(len(unique))
                np.add.at(sums,inverse[use],x[use]);np.add.at(counts,inverse[use],1)
                means.append(sums.sum(0)/counts.sum())
                boot_means.append((weights@sums)/(weights@counts)[:,None])
            deltas.append(means[1]-means[0]);boot_deltas.append(boot_means[1]-boot_means[0])
        for c in range(4):
            for d in range(c+1,4):
                a,b=deltas[c],deltas[d];ba,bb=boot_deltas[c],boot_deltas[d]
                cosine=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
                boots=(ba*bb).sum(1)/(np.linalg.norm(ba,axis=1)*np.linalg.norm(bb,axis=1))
                result.append(dict(experiment=tag,layer='feat3_20x20',class_a=CLASSES[c],class_b=CLASSES[d],
                    target_cache=cache,test_direction_cosine=cosine,
                    ci_low=float(np.quantile(boots,.025)),ci_high=float(np.quantile(boots,.975)),
                    bootstrap=200,unit='held-out source image',
                    direction='mean standardized ROI vector cluster1 minus cluster0 within class'))
    csv_write(ROOT/'results/conditional_direction_cosines.csv',result)
    write(ROOT/'direction_completion.json',dict(experiments=['T02','M04'],bootstrap=200,seed=11,
        scope='descriptive source-held-out ROI shifts, not adversarial gradient directions or causality'))
    for r in result: print(r['experiment'],r['class_a'],r['class_b'],round(r['test_direction_cosine'],3),round(r['ci_low'],3),round(r['ci_high'],3))


if __name__=='__main__': main()
