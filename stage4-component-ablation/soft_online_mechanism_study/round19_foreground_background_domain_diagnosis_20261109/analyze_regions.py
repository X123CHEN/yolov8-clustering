"""Fixed source-only clustering, conditional association and image-grouped probes."""
import argparse,csv,json,warnings
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,adjusted_rand_score
from sklearn.exceptions import ConvergenceWarning
from common import ROOT,read,write,csv_write,metadata


def entropy(counts):
    p=np.asarray(counts,dtype=np.float64).ravel();p=p/p.sum();p=p[p>0]
    return float(-(p*np.log(p)).sum())


def association(cluster,country,pattern):
    joint=np.bincount(cluster*48+country*16+pattern,minlength=96).reshape(2,3,16)
    hc=entropy(joint.sum((1,2)));hn=entropy(joint.sum((0,2)));hp=entropy(joint.sum((0,1)))
    hcn=entropy(joint.sum(2));hcp=entropy(joint.sum(1));hnp=entropy(joint.sum(0));hall=entropy(joint)
    return dict(country_nmi=2*(hc+hn-hcn)/max(hc+hn,1e-30),category_pattern_nmi=2*(hc+hp-hcp)/max(hc+hp,1e-30),country_cmi_given_categories=hcp+hnp-hp-hall,category_cmi_given_country=hcn+hnp-hn-hall)


def cm_score(cm):
    tp=np.diag(cm);recall=tp/np.maximum(cm.sum(1),1);f1=2*tp/np.maximum(cm.sum(1)+cm.sum(0),1)
    return float(recall.mean()),float(f1.mean())


def score(y,p,k):return cm_score(np.bincount(y*k+p,minlength=k*k).reshape(k,k))


def sheet(path,records,meta):
    canvas=Image.new('RGB',(1120,640),'white');draw=ImageDraw.Draw(canvas)
    fontfile=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf');font=ImageFont.truetype(str(fontfile),11) if fontfile.exists() else ImageFont.load_default()
    for j,r in enumerate(records):
        x=(j%5)*224;y=(j//5)*160
        with Image.open(r['image']) as im:
            im=im.convert('RGB');w,h=im.size;thumb=ImageOps.contain(im,(220,122));ox=x+(220-thumb.width)//2;oy=y
            d=ImageDraw.Draw(thumb)
            for box in json.loads(meta[r['image']]['boxes_json']):
                x1,y1,x2,y2,_=box;d.rectangle([max(0,x1/w*thumb.width),max(0,y1/h*thumb.height),min(thumb.width-1,x2/w*thumb.width),min(thumb.height-1,y2/h*thumb.height)],outline=(30,220,30),width=1)
            canvas.paste(thumb,(ox,oy))
        text=f"{r['image_index']} {r['country']} c{r['cluster']}\n"+Path(r['image']).stem[:29]
        draw.text((x+2,y+124),text,fill='black',font=font)
    canvas.save(path,quality=88)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--experiment',choices=['T02','M04'],required=True);a=parser.parse_args()
    out=ROOT/a.experiment;assert read(out/'extraction_complete.json')['complete'];assert not (out/'analysis_complete.json').exists()
    cfg=read(ROOT/'diagnosis_config.json');paths=read(ROOT/'image_index.json');split=read(ROOT/'image_split.json')
    with np.load(out/'region_metadata.npz') as m:
        valid=m['common_valid'];counts=m['category_counts'];country_names=m['countries'];fg_area=m['foreground_cells']/6400
    ids=np.where(valid)[0];countries=np.asarray(['India','Japan','United_States']);country=np.searchsorted(countries,country_names[valid]);assert np.array_equal(countries[country],country_names[valid])
    labels=(counts[valid]>0).astype(np.int64);pattern=(labels*(2**np.arange(4))).sum(1)
    masks=[np.isin(ids,split[s]) for s in ['train','validation','test']];assert all(mask.any() for mask in masks)
    strata=[]
    for c in countries:
        allmask=country_names==c;strata.append(dict(country=c,all_images=int(allmask.sum()),valid_images=int((allmask&valid).sum())))
    csv_write(out/'coverage_by_country.csv',strata)
    write(out/'coverage.json',dict(source_images=12742,common_valid=len(ids),excluded_indices=np.where(~valid)[0].tolist(),category_prevalence_full=(counts>0).mean(0).tolist(),category_prevalence_valid=labels.mean(0).tolist(),split_counts={s:int(mask.sum()) for s,mask in zip(['train','validation','test'],masks)},mask_scope='GT bounding-box union, includes non-disease pixels inside boxes; background means outside boxes'))
    probe_rows=[];associations=[];cluster_labels={};predictions={};cluster_tables=[];representatives=[];region_data={}
    for region in ['whole','foreground','background']:
        folder=out/region;folder.mkdir(exist_ok=True);x=np.load(out/f'{region}.npy')[valid].astype(np.float64)
        scaler=StandardScaler().fit(x[masks[0]]);z=scaler.transform(x);np.savez(folder/'scaler.npz',mean=scaler.mean_,scale=scaler.scale_)
        cluster_args=dict(cfg['clustering']);cluster_args['n_clusters']=cluster_args.pop('K')
        km=KMeans(**cluster_args).fit(z);cluster=km.labels_.astype(np.int64);distance=km.transform(z)**2;cluster_labels[region]=cluster
        np.savez(folder/'clustering.npz',source_image_indices=ids,labels=cluster,centers=km.cluster_centers_,squared_distances=distance)
        assoc=association(cluster,country,pattern);rng=np.random.default_rng(11);null_country=[];null_category=[]
        groups_category=[np.where(pattern==v)[0] for v in np.unique(pattern)];groups_country=[np.where(country==v)[0] for v in range(3)]
        for _ in range(200):
            n=country.copy();c=pattern.copy()
            for group in groups_category:n[group]=rng.permutation(n[group])
            for group in groups_country:c[group]=rng.permutation(c[group])
            null_country.append(association(cluster,n,pattern)['country_cmi_given_categories']);null_category.append(association(cluster,country,c)['category_cmi_given_country'])
        associations.append(dict(experiment=a.experiment,region=region,images=len(ids),**assoc,country_cmi_null_median=float(np.median(null_country)),category_cmi_null_median=float(np.median(null_category)),country_conditional_permutation_p=(1+int(np.sum(np.asarray(null_country)>=assoc['country_cmi_given_categories'])))/201,category_conditional_permutation_p=(1+int(np.sum(np.asarray(null_category)>=assoc['category_cmi_given_country'])))/201))
        for c in range(2):
            for n,name in enumerate(countries):cluster_tables.append(dict(experiment=a.experiment,region=region,cluster=c,country=str(name),images=int(((cluster==c)&(country==n)).sum())))
        region_data[region]=(cluster,distance)
        targets={'country':country,**{f'presence_D{code}':labels[:,j] for j,code in enumerate(['00','10','20','40'])}}
        for name,y in targets.items():
            k=3 if name=='country' else 2
            model=LogisticRegression(C=1,class_weight='balanced',max_iter=1000,solver='lbfgs',random_state=11)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',ConvergenceWarning);model.fit(z[masks[0]],y[masks[0]])
            assert not any(issubclass(w.category,ConvergenceWarning) for w in caught),(a.experiment,region,name,'probe did not converge')
            np.savez(folder/f'{name}_model.npz',coef=model.coef_,intercept=model.intercept_,classes=model.classes_,iterations=model.n_iter_)
            for split_name,mask in [('validation',masks[1]),('test',masks[2])]:
                truth=y[mask];pred=model.predict(z[mask]);ba,f1=score(truth,pred,k)
                rng=np.random.default_rng(11);boot=[]
                for _ in range(200):
                    sample=rng.integers(0,len(truth),len(truth));boot.append(score(truth[sample],pred[sample],k))
                interval=np.quantile(boot,[.025,.975],axis=0)
                probe_rows.append(dict(experiment=a.experiment,region=region,probe=name,split=split_name,samples=len(truth),balanced_accuracy=ba,macro_f1=f1,ba_ci_low=float(interval[0,0]),ba_ci_high=float(interval[1,0]),f1_ci_low=float(interval[0,1]),f1_ci_high=float(interval[1,1])))
                np.savez(folder/f'{name}_{split_name}_predictions.npz',image_indices=ids[mask],truth=truth,prediction=pred)
                if split_name=='test':predictions[region,name]=(truth,pred,k)
        print('REGION_SOURCE_ANALYSIS',a.experiment,region,'complete',flush=True)
    csv_write(out/'associations.csv',associations);csv_write(out/'probe_summary.csv',probe_rows);csv_write(out/'country_cluster_counts.csv',cluster_tables)
    effects=[];rng=np.random.default_rng(11);boots=rng.integers(0,len(ids),size=(200,len(ids)))
    for region in ['foreground','background']:
        before=association(cluster_labels['whole'],country,pattern);after=association(cluster_labels[region],country,pattern);boot={k:[] for k in before}
        for sample in boots:
            b=association(cluster_labels['whole'][sample],country[sample],pattern[sample]);c=association(cluster_labels[region][sample],country[sample],pattern[sample])
            for k in before:boot[k].append(c[k]-b[k])
        for k in before:
            ci=np.quantile(boot[k],[.025,.975]);effects.append(dict(experiment=a.experiment,region=region,metric=k,delta=float(after[k]-before[k]),ci_low=float(ci[0]),ci_high=float(ci[1]),scope='image bootstrap conditional on fixed fitted clusters'))
    csv_write(out/'paired_association_effects.csv',effects)
    effects=[]
    for region in ['foreground','background']:
        for name in ['country','presence_D00','presence_D10','presence_D20','presence_D40']:
            truth,old,k=predictions['whole',name];same,new,_=predictions[region,name];assert np.array_equal(truth,same)
            old_ba=score(truth,old,k)[0];new_ba=score(truth,new,k)[0];rng=np.random.default_rng(11);boot=[]
            for _ in range(200):
                sample=rng.integers(0,len(truth),len(truth));boot.append(score(truth[sample],new[sample],k)[0]-score(truth[sample],old[sample],k)[0])
            ci=np.quantile(boot,[.025,.975]);effects.append(dict(experiment=a.experiment,region=region,probe=name,delta_ba=new_ba-old_ba,ci_low=float(ci[0]),ci_high=float(ci[1]),test_images=len(truth)))
    csv_write(out/'paired_probe_effects.csv',effects)
    meta=metadata();sheets=out/'representatives';sheets.mkdir(exist_ok=True)
    for region,(cluster,distance) in region_data.items():
        nearest=distance.min(1);gap=np.abs(distance[:,0]-distance[:,1])/distance.sum(1).clip(1e-30)
        for c in [0,1]:
            local=np.where(cluster==c)[0]
            selections={'near_center':local[np.argsort(nearest[local])[:20]],'ambiguous':local[np.argsort(gap[local])[:20]],'far_from_centers':local[np.argsort(nearest[local])[::-1][:20]]}
            for mode,selected in selections.items():
                records=[]
                for i in selected:
                    record=dict(experiment=a.experiment,region=region,cluster=c,selection=mode,image_index=int(ids[i]),image=paths[ids[i]],country=str(country_names[ids[i]]),category_counts=counts[ids[i]].tolist(),squared_distance0=float(distance[i,0]),squared_distance1=float(distance[i,1]),relative_distance_gap=float(gap[i]),foreground_fraction=float(fg_area[ids[i]]));representatives.append(record);records.append(record)
                sheet(sheets/f'{region}_c{c}_{mode}.jpg',records,meta)
    write(out/'representative_index.json',representatives)
    cluster_agreement=[dict(experiment=a.experiment,first=x,second=y,ari=float(adjusted_rand_score(cluster_labels[x],cluster_labels[y]))) for x,y in [('whole','foreground'),('whole','background'),('foreground','background')]];csv_write(out/'region_cluster_agreement.csv',cluster_agreement)
    write(out/'analysis_complete.json',dict(complete=True,source_only=True,experiment=a.experiment,common_valid_images=len(ids),models_optimized=False,probe_regularization_C=1,K=2,bootstrap_repeats=200,conditional_permutations=200,unseen_ap_read=False,cluster_bootstrap_refit=False,report_pending='combined source report',representative_sheets=36//2))
    print('REGION_SOURCE_ANALYSIS_COMPLETE',a.experiment,flush=True)


if __name__=='__main__':main()
