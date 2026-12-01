"""Fit the selected-state source class priors on the fixed probe-train images."""
import numpy as np
from common import ROOT,read,write


def main():
    folder=ROOT/'refresh035_before';index=read(folder/'roi_index.json')
    owners=np.asarray([r['image_index'] for r in index]);classes=np.asarray([r['category'] for r in index])
    counts=np.bincount(owners,minlength=12742);weights=1./counts[owners]
    split=read(ROOT/'image_split.json');mask=np.isin(owners,split['train'])
    q=np.load(folder/'actual_soft_targets.npy').astype(np.float64)
    prior=np.stack([np.average(q[owners[mask&(classes==c)]],axis=0,weights=weights[mask&(classes==c)]) for c in range(4)])
    prior/=prior.sum(1,keepdims=True)
    with np.load(ROOT/'permutation_indices.npz') as p:
        assert np.array_equal(p['test_roi_indices'],np.where(np.isin(owners,split['test']))[0])
    write(ROOT/'fitted_priors.json',dict(fitted_image_split='train',priors={'selected_actual_q':dict(class_prior=prior.tolist())},
        weighting='1 / valid ROI count in image',selected_checkpoint=read(folder/'completion.json')['checkpoint']))
    print('SELECTED_STATE_SOURCE_PRIOR_FITTED',flush=True)


if __name__=='__main__':main()
