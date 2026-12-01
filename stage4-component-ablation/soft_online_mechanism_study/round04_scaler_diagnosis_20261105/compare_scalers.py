"""Isolate source-only channel scaling on completed detection EMA representations."""
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits

SUITE=Path(__file__).resolve().parent
PROJECT=SUITE.parents[2]
T0=111.03002952565828

def entropy(q):return -(q*np.log(np.maximum(q,1e-30))).sum(1)
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def csv_write(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    s0=PROJECT/'stage0-latent_domain_analysis/results'
    mean,scale=[np.load(s0/n) for n in ['scaler_mean.npy','scaler_scale.npy']]
    metadata={str(Path(r['image_path']).resolve()):r for r in csv.DictReader((PROJECT/'stage0-latent_domain_analysis/features/metadata.csv').open())}
    metrics=[];pairs=[]
    for tag in ['M01','M04']:
        inp=SUITE/'results/features'/tag;assert (inp/'completion.json').exists()
        paths=json.loads((inp/'image_index.json').read_text());assert len(paths)==12742
        country=np.array([metadata[p]['country'] for p in paths])
        classes=np.array([[any(int(b[4])==k for b in json.loads(metadata[p]['boxes_json'])) for k in range(4)] for p in paths])
        for checkpoint in ['best_ema','last_ema']:
            raw=np.load(inp/f'{checkpoint}_feat1.npy').astype(np.float64)
            assert raw.shape==(12742,256) and np.isfinite(raw).all()
            out=SUITE/'results/scaler_comparison'/tag/checkpoint;out.mkdir(parents=True,exist_ok=True)
            refit=StandardScaler().fit(raw)
            fixed=(raw-mean)/scale;current=refit.transform(raw)
            np.savez(out/'scalers.npz',s0_mean=mean,s0_scale=scale,current_mean=refit.mean_,current_scale=refit.scale_)
            assignments={}
            for name,x in [('s0',fixed),('source_refit',current)]:
                model=KMeans(n_clusters=2,n_init=10,random_state=2,max_iter=300,tol=1e-4,algorithm='lloyd').fit(x)
                labels=model.labels_;centers=model.cluster_centers_
                d=np.stack([np.square(x-v).sum(1) for v in centers],1)
                z=-d/T0;z-=z.max(1,keepdims=True);q=np.exp(z);q/=q.sum(1,keepdims=True)
                nearest=d.min(1);far=nearest>=np.quantile(nearest,.95)
                row=dict(experiment=tag,checkpoint=checkpoint,scaler=name,images=len(paths),temperature=T0,
                    entropy=float(entropy(q).mean()),cluster0=int((labels==0).sum()),cluster1=int((labels==1).sum()),
                    country_nmi=float(normalized_mutual_info_score(country,labels)),
                    nearest_squared_distance_per_dimension=float(nearest.mean()/x.shape[1]),
                    median_distance_margin=float(np.median(np.abs(d[:,0]-d[:,1]))),
                    far_high_confidence_fraction=float((q.max(1)[far]>=.9).mean()),
                    kmeans_iterations=int(model.n_iter_))
                for k in range(4):row[f'class{k}_presence_nmi']=float(normalized_mutual_info_score(classes[:,k],labels))
                metrics.append(row);assignments[name]=(labels,q)
                np.savez_compressed(out/f'{name}.npz',labels=labels,soft=q,centers=centers,distances=d)
            a,qa=assignments['s0'];b,qb=assignments['source_refit'];swap=np.mean(a!=b)>.5
            if swap:b=1-b;qb=qb[:,::-1]
            pair=dict(experiment=tag,checkpoint=checkpoint,ari=float(adjusted_rand_score(a,b)),
                aligned_hard_change=float(np.mean(a!=b)),target_js=float((entropy((qa+qb)/2)-(entropy(qa)+entropy(qb))/2).mean()),
                mean_abs_s0_channel_mean=float(np.abs(fixed.mean(0)).mean()),
                s0_channel_std_median=float(np.median(fixed.std(0))),s0_channel_std_p95=float(np.quantile(fixed.std(0),.95)),
                checkpoint_path=json.loads((inp/f'{checkpoint}_metadata.json').read_text())['checkpoint'])
            pairs.append(pair);write(out/'pair.json',pair)
    csv_write(SUITE/'results/scaler_metrics.csv',metrics);csv_write(SUITE/'results/scaler_pairs.csv',pairs)
    text=['# 标准化敏感性诊断结果','','两臂使用相同源训练feat1、相同K-means和相同实际T0，仅标准化改变；下表是几何与监督变化，不是检测收益。','','| 实验 | checkpoint | ARI | 对齐标签变化/% | 目标JS | S0通道std中位数 | S0通道std P95 |','|---|---|---:|---:|---:|---:|---:|']
    for x in pairs:text.append(f"| {x['experiment']} | {x['checkpoint']} | {x['ari']:.6f} | {100*x['aligned_hard_change']:.3f} | {x['target_js']:.6f} | {x['s0_channel_std_median']:.4f} | {x['s0_channel_std_p95']:.4f} |")
    text+=['','国家与图像级类别NMI、簇规模、目标熵和远中心置信度见[完整指标](results/scaler_metrics.csv)。源训练重新标准化改变通道权重；不同空间的距离不能直接作为优劣分数。所有模型均为已完成100轮实验的既定best/last检测EMA，不重建历史Student刷新轨迹，不据单一ARI、熵或NMI决定检测训练。']
    (SUITE/'诊断结果.md').write_text('\n'.join(text)+'\n')
    write(SUITE/'completion.json',dict(complete=True,experiments=['M01','M04'],checkpoints_per_experiment=2,source_images=12742,fit_uses_source_only=True,new_detector_training=False))
    print('COMPLETE scaler diagnosis',flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=2):main()
