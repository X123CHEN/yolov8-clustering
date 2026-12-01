"""Replay whole/background descriptors under the unchanged training S0 scaler."""
import numpy as np
from sklearn.cluster import KMeans
from common import ROOT,PROJECT,read,write,csv_write
from analyze_regions import association


def main():
    mean=np.load(PROJECT/'stage0-latent_domain_analysis/results/scaler_mean.npy');scale=np.load(PROJECT/'stage0-latent_domain_analysis/results/scaler_scale.npy');rows=[]
    for tag in ['T02','M04']:
        with np.load(ROOT/tag/'region_metadata.npz') as m:
            valid=m['common_valid'];country=np.searchsorted(np.array(['India','Japan','United_States']),m['countries'][valid]);classes=(m['category_counts'][valid]>0).astype(int);pattern=(classes*2**np.arange(4)).sum(1)
        for region in ['whole','background']:
            z=(np.load(ROOT/tag/f'{region}.npy')[valid].astype(np.float64)-mean)/scale
            fit=KMeans(n_clusters=2,init='k-means++',n_init=10,random_state=2,max_iter=300,tol=.0001,algorithm='lloyd').fit(z)
            d=fit.transform(z)**2;t=111.03002952565828;logits=-d/t;logits-=logits.max(1,keepdims=True);q=np.exp(logits);q/=q.sum(1,keepdims=True)
            rows.append(dict(experiment=tag,region=region,scaler='unchanged S0',**association(fit.labels_,country,pattern),cluster0=int((fit.labels_==0).sum()),cluster1=int((fit.labels_==1).sum()),entropy_at_T0=float(-(q*np.log(q.clip(1e-30))).sum(1).mean())))
    csv_write(ROOT/'fixed_S0_comparison.csv',rows);write(ROOT/'fixed_S0_complete.json',dict(complete=True,source_only=True,refit_scaler=False,temperature_changed=False,scope='frozen selected EMA descriptors; not an epoch025 training outcome'))
    print('FIXED_S0_SOURCE_COMPARISON_COMPLETE',rows,flush=True)


if __name__=='__main__':main()
