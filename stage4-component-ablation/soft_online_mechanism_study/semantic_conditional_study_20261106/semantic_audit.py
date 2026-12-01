"""Source-only contingency, conditional association and representative images."""
import html
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

from common import ROOT, CLASSES, experiments, metadata, read, write, csv_write


def encode(values):
    return np.unique(values, axis=0, return_inverse=True)[1]


def conditional_mi(x, y, z):
    nx, ny, nz = int(x.max())+1, int(y.max())+1, int(z.max())+1
    a = np.bincount((z*nx+x)*ny+y, minlength=nz*nx*ny).reshape(nz,nx,ny).astype(float)
    total = a.sum()
    px, py, pz = a.sum(2), a.sum(1), a.sum((1,2))
    expected = px[:,:,None]*py[:,None,:] / np.maximum(pz[:,None,None], 1)
    mask = a > 0
    return float((a[mask] / total * np.log(a[mask] / expected[mask])).sum())


def conditional_test(x, y, z, rng):
    observed = conditional_mi(x,y,z)
    groups = [np.flatnonzero(z == value) for value in np.unique(z)]
    null = []
    for _ in range(199):
        perm = y.copy()
        for ids in groups:
            perm[ids] = rng.permutation(y[ids])
        null.append(conditional_mi(x,perm,z))
    return dict(cmi_nats=observed, permutation_null_mean=float(np.mean(null)),
        excess_cmi_nats=observed-float(np.mean(null)),
        p_permutation=float((1+np.sum(np.array(null)>=observed))/200),
        permutations=199, strata=len(groups),
        singleton_strata=sum(len(ids)==1 for ids in groups))


def representatives(tag, epoch, folder, paths, meta, counts, hard, q, distance, selected_epoch):
    out = ROOT / 'results/representatives' / tag / f'epoch_{epoch:03d}'
    out.mkdir(parents=True, exist_ok=True)
    nearest = distance.min(1)
    entropy = -(q*np.log(np.maximum(q,1e-30))).sum(1)
    rows = []
    for cluster in range(2):
        ids = np.flatnonzero(hard==cluster)
        rankings = dict(near_center=ids[np.argsort(nearest[ids],kind='stable')[:20]],
            ambiguous=ids[np.argsort(-entropy[ids],kind='stable')[:20]],
            far_center=ids[np.argsort(-nearest[ids],kind='stable')[:20]])
        for kind, chosen in rankings.items():
            canvas = Image.new('RGB', (1280, 1600), 'white')
            draw = ImageDraw.Draw(canvas)
            for rank, i in enumerate(chosen):
                x,y=(rank%4)*320,(rank//4)*320
                with Image.open(paths[i]) as im:
                    canvas.paste(ImageOps.contain(im.convert('RGB'),(314,235)),(x,y))
                desc = ','.join(f'{c}:{v}' for c,v in zip(CLASSES,counts[i]) if v)
                lines = [f'{tag} e{epoch} c{cluster} {kind} #{rank+1}',
                    meta[paths[i]]['country']+' '+desc,
                    f'q={q[i,0]:.3f}/{q[i,1]:.3f} H={entropy[i]:.3f}',
                    f'd={distance[i,0]:.1f}/{distance[i,1]:.1f}',
                    paths[i].split('/')[-1]]
                for j,line in enumerate(lines):
                    draw.text((x+2,y+239+15*j), line, fill='black')
                rows.append(dict(experiment=tag, epoch=epoch,
                    checkpoint_context=str(folder/'best_epoch_weights.pth'),
                    selected_epoch=selected_epoch,
                    feature_checkpoint='stage0 features' if epoch==0 else 'refresh feature model from run_config; historical weights unavailable',
                    cluster=cluster, kind=kind, rank=rank+1, image=paths[i],
                    country=meta[paths[i]]['country'],
                    image_classes=';'.join(c for c,v in zip(CLASSES,counts[i]) if v),
                    instance_counts=json.dumps(counts[i].tolist()),
                    q0=float(q[i,0]),q1=float(q[i,1]),d0=float(distance[i,0]),d1=float(distance[i,1]),
                    sheet=str(out/f'c{cluster}_{kind}.jpg')))
            canvas.save(out/f'c{cluster}_{kind}.jpg',quality=88)
    csv_write(out/'index.csv',rows)
    return rows


def main():
    folders, meta = experiments(), metadata()
    countries_order = ['India','Japan','United_States']
    country_rows, class_rows, association, rep_rows, relation_rows = [],[],[],[],[]
    rng=np.random.default_rng(11)
    for tag in ['T02','M04','T19','T25']:
        folder=folders[tag]
        paths=read(folder/'domain_cache/image_index.json')
        assert paths==read(ROOT/'image_index.json')
        counts=np.array([np.bincount([int(b[4]) for b in json.loads(meta[p]['boxes_json'])],minlength=4) for p in paths])
        presence=counts>0
        countries=np.array([countries_order.index(meta[p]['country']) for p in paths])
        pattern=encode(presence.astype(int))
        count_pattern=encode(np.minimum(counts,3))
        best=read(folder/'best_checkpoint.json')['epoch']
        files=sorted((folder/'domain_cache').glob('epoch_*.npz'))
        epochs=[int(p.stem.split('_')[1]) for p in files]
        active=max(e for e in epochs if e<best)
        chosen_epochs={0,active,epochs[-1]}
        with np.load(files[0]) as initial:
            hard0=initial['hard'].copy()
        for epoch,file in zip(epochs,files):
            with np.load(file) as cache:
                hard,q,d=[cache[k].copy() for k in ['hard','soft','distances']]
            if np.mean(hard!=hard0) > np.mean(1-hard!=hard0):
                hard,q,d=1-hard,q[:,::-1],d[:,::-1]
            info=dict(experiment=tag,epoch=epoch,samples=len(paths),selected_epoch=best,
                active_at_best=epoch==active,instance_count=int(counts.sum()),
                country_nmi=float(normalized_mutual_info_score(countries,hard)),
                country_ari=float(adjusted_rand_score(countries,hard)),
                multilabel_presence_nmi=float(normalized_mutual_info_score(pattern,hard)))
            for label,x,z in [('class_presence_given_country',pattern,countries),
                              ('country_given_class_presence',countries,pattern),
                              ('country_given_class_count_bins',countries,count_pattern)]:
                association.append(dict(**info, analysis=label,**conditional_test(x,hard,z,rng)))
            for k in range(2):
                cluster=hard==k
                for country,value in zip(countries_order,range(3)):
                    n=int((cluster & (countries==value)).sum())
                    country_rows.append(dict(experiment=tag,epoch=epoch,cluster=k,country=country,count=n,
                        country_total=int((countries==value).sum()),cluster_total=int(cluster.sum()),
                        fraction_within_country=n/int((countries==value).sum()),
                        fraction_within_cluster=n/int(cluster.sum())))
                for c in range(4):
                    for level,values in [('image_presence',presence[:,c]),('instances',counts[:,c])]:
                        n=int(values[cluster].sum())
                        class_rows.append(dict(experiment=tag,epoch=epoch,cluster=k,level=level,
                            disease=CLASSES[c],count=n,class_total=int(values.sum()),
                            fraction_class_in_cluster=n/max(int(values.sum()),1),
                            cluster_images=int(cluster.sum()),
                            image_presence_nmi=float(normalized_mutual_info_score(presence[:,c],hard))))
            changed=hard!=hard0
            for c in range(4):
                n=counts[:,c].astype(np.int64)
                denominator=int(n.sum()*(n.sum()-1)//2-(n*(n-1)//2).sum())
                changed_pairs=int(n[changed].sum()*n[~changed].sum())
                relation_rows.append(dict(experiment=tag,epoch=epoch,disease=CLASSES[c],
                    ari_initial=float(adjusted_rand_score(hard0,hard)),
                    aligned_label_change=float(changed.mean()),
                    possible_same_class_cross_image_pairs=denominator,
                    domain_relation_changed_pairs=changed_pairs,
                    changed_pair_fraction=changed_pairs/max(denominator,1),
                    scope='all source annotated instance pairs, not sampled or mined FAB pairs'))
            if epoch in chosen_epochs:
                rep_rows.extend(representatives(tag,epoch,folder,paths,meta,counts,hard,q,d,best))
                fig,ax=plt.subplots(figsize=(5,3))
                table=np.array([[(hard[countries==c]==k).sum() for k in range(2)] for c in range(3)])
                ax.imshow(table,cmap='Blues',aspect='auto')
                for (i,j),value in np.ndenumerate(table): ax.text(j,i,str(value),ha='center',va='center')
                ax.set(xticks=[0,1],xticklabels=['Cluster 0','Cluster 1'],yticks=[0,1,2],
                    yticklabels=countries_order,title=f'{tag} target cache epoch {epoch}')
                fig.tight_layout()
                out=ROOT/'results/heatmaps';out.mkdir(parents=True,exist_ok=True)
                fig.savefig(out/f'{tag}_epoch{epoch:03d}.png',dpi=140);plt.close(fig)
            print(tag,epoch,'semantic statistics complete',flush=True)
    for name,rows in [('country_cluster.csv',country_rows),('class_cluster.csv',class_rows),
                      ('conditional_associations.csv',association),('representative_images.csv',rep_rows),
                      ('fab_label_relations.csv',relation_rows)]:
        csv_write(ROOT/'results'/name,rows)
    content=['<!doctype html><meta charset="utf-8"><title>Source representatives</title>',
        '<h1>源训练代表图像</h1><p>每页20张；完整样本信息见representative_images.csv。</p>']
    for sheet in sorted({r['sheet'] for r in rep_rows}):
        rel=str(__import__('pathlib').Path(sheet).relative_to(ROOT))
        content.append(f'<h2>{html.escape(rel)}</h2><a href="{rel}"><img loading="lazy" width="960" src="{rel}"></a>')
    (ROOT/'representatives.html').write_text('\n'.join(content))
    write(ROOT/'semantic_completion.json',dict(experiments=4,version_records=len(association)//3,
        representative_rows=len(rep_rows),source_images=12742,seed=11,
        visual_review='pending',conditional_permutations=199))


if __name__=='__main__': main()
