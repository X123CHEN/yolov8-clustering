"""Fixed source category probes on paired epoch035 Student ROI features."""
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from common import ROOT,read,write,csv_write
from probe_helpers import run_probe


def main():
    split=read(ROOT/'C05/image_split.json');summary=[];predictions={}
    for tag in ['C05','C07']:
        folder=ROOT/tag/'refresh035_before';out=ROOT/tag/'category_probe';out.mkdir(exist_ok=True)
        assert not (out/'completion.json').exists()
        index=read(folder/'roi_index.json');owners=np.asarray([r['image_index'] for r in index]);labels=np.asarray([r['category'] for r in index]);x=np.load(folder/'roi_feat3.npy').astype(np.float64)
        masks=[np.isin(owners,split[name]) for name in ['train','validation','test']]
        scaler=StandardScaler().fit(x[masks[0]]);z=scaler.transform(x);np.savez(out/'scaler.npz',mean=scaler.mean_,scale=scaler.scale_)
        results=run_probe(z,labels,owners,masks,out,'roi_category',4,np.random.default_rng(11))
        for r in results:summary.append(dict(experiment=tag,**r))
        with np.load(out/'roi_category_test_predictions.npz') as p:predictions[tag]={k:p[k].copy() for k in p}
        write(out/'completion.json',dict(complete=True,source_only=True,epoch=35,probe='fixed C1 balanced multinomial logistic regression',student_updates=0,head_updates=0))
    a=predictions['C05'];b=predictions['C07'];assert np.array_equal(a['truth'],b['truth']) and np.array_equal(a['image_index'],b['image_index'])
    truth=a['truth'];ids=a['image_index'];unique,inv=np.unique(ids,return_inverse=True)
    cms={}
    for tag,p in predictions.items():
        cm=np.zeros((len(unique),16),dtype=np.int64);np.add.at(cm,(inv,truth*4+p['prediction']),1);cms[tag]=cm
    def ba(cm):return np.mean(np.diag(cm)/np.maximum(cm.sum(1),1))
    old=ba(cms['C05'].sum(0).reshape(4,4));new=ba(cms['C07'].sum(0).reshape(4,4));rng=np.random.default_rng(11);boot=[]
    for _ in range(200):
        w=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)))
        boot.append(ba((w@cms['C07']).reshape(4,4))-ba((w@cms['C05']).reshape(4,4)))
    write(ROOT/'paired_category_probe.json',dict(source_only=True,epoch=35,C05_ba=float(old),C07_ba=float(new),delta_ba=float(new-old),delta_ci=np.quantile(boot,[.025,.975]).tolist(),bootstrap=200,test_images=len(unique),test_rois=len(truth)))
    csv_write(ROOT/'category_probe_summary.csv',summary);print('MATCHED035_CATEGORY_PROBES_COMPLETE',flush=True)


if __name__=='__main__':main()
