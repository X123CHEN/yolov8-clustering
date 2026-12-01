"""Source-only feature and metric comparisons on selected detection EMA checkpoints."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from threadpoolctl import threadpool_limits

from cache_diagnostics import ROOT, PROJECT, read, write, csv_write, entropy, membership


def distance(x, c):
    return np.stack([np.square(x-v).sum(1) for v in c],1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',required=True)
    args = parser.parse_args()
    tag = args.experiment
    inp = ROOT/'results/features'/tag
    assert (inp/'completion.json').exists()
    out = ROOT/'results/representation_comparison'/tag
    out.mkdir(parents=True,exist_ok=True)
    paths = read(inp/'image_index.json')
    metadata = {str(Path(r['image_path']).resolve()):r for r in
                csv.DictReader((PROJECT/'stage0-latent_domain_analysis/features/metadata.csv').open())}
    country = np.array([metadata[p]['country'] for p in paths])
    classes = np.array([[any(int(b[4])==k for b in json.loads(metadata[p]['boxes_json']))
                        for k in range(4)] for p in paths])
    s0 = PROJECT/'stage0-latent_domain_analysis/results'
    s0mean, s0scale = [np.load(s0/n) for n in ['scaler_mean.npy','scaler_scale.npy']]
    raw1,raw2 = [np.load(inp/f'best_ema_feat{i}.npy').astype(np.float64) for i in [1,2]]
    xfixed = (raw1-s0mean)/s0scale
    xcat = np.concatenate([raw1,raw2],1)
    scale1,scale12 = StandardScaler().fit(raw1),StandardScaler().fit(xcat)
    # Both C1 arms fit channel-wise scaling on the same source training set.
    x1,x12 = scale1.transform(raw1),scale12.transform(xcat)
    np.savez(out/'source_scalers.npz',feat1_mean=scale1.mean_,feat1_scale=scale1.scale_,
             feat12_mean=scale12.mean_,feat12_scale=scale12.scale_,s0_mean=s0mean,s0_scale=s0scale)
    cases = [('feat1_s0_kmeans',xfixed,'kmeans'),('feat1_s0_gmm_diag',xfixed,'gmm'),
             ('feat1_refit_kmeans',x1,'kmeans'),('feat12_refit_kmeans',x12,'kmeans')]
    summaries, composition, representatives = [],[],[]
    labels_by_case = {}
    for name,x,kind in cases:
        print(tag,name,'fit',flush=True)
        if kind == 'kmeans':
            model = KMeans(n_clusters=2,n_init=10,random_state=2,max_iter=300,tol=1e-4,algorithm='lloyd').fit(x)
            centers,labels = model.cluster_centers_,model.labels_
            d = distance(x,centers)
            temp = .5*np.median(np.abs(d[:,0]-d[:,1]))
            q = membership(d,temp)
            detail = dict(temperature=float(temp),iterations=int(model.n_iter_),inertia=float(model.inertia_))
            repeats = [KMeans(n_clusters=2,n_init=10,random_state=seed,max_iter=300,tol=1e-4,algorithm='lloyd').fit_predict(x)
                       for seed in [11,23]]
        else:
            model = GaussianMixture(n_components=2,covariance_type='diag',n_init=3,random_state=2,
                                    max_iter=300,reg_covar=1e-6,tol=1e-3).fit(x)
            q = model.predict_proba(x)
            labels,centers = q.argmax(1),model.means_
            d = distance(x,centers)
            detail = dict(converged=bool(model.converged_),iterations=int(model.n_iter_),
                lower_bound=float(model.lower_bound_),priors=model.weights_.tolist(),
                covariance_min=float(model.covariances_.min()),covariance_max=float(model.covariances_.max()))
            repeats = [GaussianMixture(n_components=2,covariance_type='diag',n_init=3,random_state=seed,
                       max_iter=300,reg_covar=1e-6,tol=1e-3).fit_predict(x) for seed in [11,23]]
            np.savez(out/f'{name}_parameters.npz',means=centers,covariance=model.covariances_,priors=model.weights_,
                     log_density=model.score_samples(x))
        labels_by_case[name] = labels
        h = entropy(q)
        nearest = d.min(1)
        far = nearest >= np.quantile(nearest,.95)
        summary = dict(experiment=tag,method=name,dimension=x.shape[1],samples=len(x),
            entropy=float(h.mean()),max_probability=float(q.max(1).mean()),
            cluster0=int((labels==0).sum()),cluster1=int((labels==1).sum()),
            country_nmi=float(normalized_mutual_info_score(country,labels)),
            mean_squared_distance_per_dimension=float(nearest.mean()/x.shape[1]),
            far_high_confidence_fraction=float((q.max(1)[far]>=.9).mean()),
            ari_seed11=float(adjusted_rand_score(labels,repeats[0])),ari_seed23=float(adjusted_rand_score(labels,repeats[1])),
            silhouette_sample2000=float(silhouette_score(x,labels,sample_size=2000,random_state=11)))
        for k in range(4):
            summary[f'class{k}_presence_nmi'] = float(normalized_mutual_info_score(classes[:,k],labels))
        summaries.append(summary)
        write(out/f'{name}_fit.json',detail)
        np.savez_compressed(out/f'{name}_assignment.npz',labels=labels,probability=q,centers=centers,distances=d)
        for k in range(2):
            ids = np.flatnonzero(labels==k)
            for c in sorted(set(country)):
                composition.append(dict(experiment=tag,method=name,cluster=k,kind='country',label=c,count=int((country[ids]==c).sum()),total=len(ids)))
            for cls,cn in enumerate(['D00','D10','D20','D40']):
                composition.append(dict(experiment=tag,method=name,cluster=k,kind='image_class_presence',label=cn,count=int(classes[ids,cls].sum()),total=len(ids)))
            for category,chosen in [('near',ids[np.argsort(nearest[ids])[:4]]),
                                    ('high_entropy',ids[np.argsort(h[ids])[-4:]]),('far',ids[np.argsort(nearest[ids])[-4:]])]:
                for i in chosen:
                    representatives.append(dict(experiment=tag,method=name,cluster=k,kind=category,image=paths[i],entropy=float(h[i]),distance=float(nearest[i])))
    csv_write(out/'metrics.csv',summaries)
    csv_write(out/'composition.csv',composition)
    csv_write(out/'representatives.csv',representatives)
    drift = {}
    for checkpoint in ['best_ema','last_ema']:
        x = (np.load(inp/f'{checkpoint}_feat1.npy').astype(np.float64)-s0mean)/s0scale
        drift[checkpoint] = dict(mean_abs_channel_mean=float(np.abs(x.mean(0)).mean()),
            channel_std_median=float(np.median(x.std(0))),channel_std_p95=float(np.quantile(x.std(0),.95)),
            mean_squared_norm=float(np.square(x).sum(1).mean()))
    write(out/'s0_distribution_drift.json',drift)
    write(out/'completion.json',dict(experiment=tag,checkpoint=read(inp/'best_ema_metadata.json'),
        methods=len(cases),ari_feature_change=float(adjusted_rand_score(labels_by_case['feat1_refit_kmeans'],labels_by_case['feat12_refit_kmeans'])),
        ari_metric_change=float(adjusted_rand_score(labels_by_case['feat1_s0_kmeans'],labels_by_case['feat1_s0_gmm_diag'])),
        note='C1 refits both source-only scalers; C2 preserves S0. No detection training or unseen-domain selection.'))
    print('COMPLETE',tag,flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
