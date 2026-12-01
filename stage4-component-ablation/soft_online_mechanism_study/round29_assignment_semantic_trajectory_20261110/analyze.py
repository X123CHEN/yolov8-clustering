"""Source-only semantic associations of the saved C08 and C10 target trajectories."""
import csv,json
from pathlib import Path
import numpy as np
from common import ROOT,read,write,csv_write


def entropy(counts):
    p=counts/counts.sum();p=p[p>0];return float(-(p*np.log(p)).sum())


def mi(counts):
    n=counts.sum()
    if n==0:return 0.
    p=counts/n;den=p.sum(1,keepdims=True)*p.sum(0,keepdims=True);mask=p>0
    return float((p[mask]*np.log(p[mask]/den[mask])).sum())


def metrics(counts):
    country=counts.sum(1);pattern=counts.sum(0);n=counts.sum()
    return dict(country_NMI=2*mi(country)/max(entropy(country.sum(0))+entropy(country.sum(1)),1e-30),class_pattern_NMI=2*mi(pattern)/max(entropy(pattern.sum(0))+entropy(pattern.sum(1)),1e-30),class_CMI_given_country=sum(c.sum()/n*mi(c) for c in counts),country_CMI_given_class=sum(counts[:,i].sum()/n*mi(counts[:,i]) for i in range(16)))


def js(a,b):
    m=(a+b)/2
    return .5*((a*np.log(np.maximum(a,1e-30)/np.maximum(m,1e-30))).sum(1)+(b*np.log(np.maximum(b,1e-30)/np.maximum(m,1e-30))).sum(1))


def main():
    assert not (ROOT/'completion.json').exists();cfg=read(ROOT/'diagnosis_config.json');paths=read(cfg['source_image_index']);metadata={r['image_path']:r for r in csv.DictReader(Path(cfg['metadata']).open())};countries=sorted({metadata[p]['country'] for p in paths});assert len(countries)==3
    country=np.array([countries.index(metadata[p]['country']) for p in paths]);pattern=[]
    for p in paths:
        value=0
        for x1,y1,x2,y2,category in json.loads(metadata[p]['boxes_json']):
            if x2>x1 and y2>y1:value|=1<<int(category)
        pattern.append(value)
    pattern=np.array(pattern);n=len(paths);assert n==12742
    def counts(labels,weight=None):return np.bincount((country*16+pattern)*2+labels,weights=weight,minlength=3*16*2).reshape(3,16,2)
    rows=[];early={}
    for tag,key in [('C08','control_run'),('C10','source_run')]:
        run=Path(cfg[key]);assert read(run/'domain_cache/image_index.json')==paths
        with np.load(run/'domain_cache/epoch_000.npz') as c:previous=c['soft'].astype(np.float64)
        for epoch in cfg['epochs']:
            center=25+10*((epoch-25)//10);assignment=epoch if tag=='C10' else center;daily=assignment!=center
            path=run/'domain_cache'/('assignment_updates' if daily else '')/f'epoch_{assignment:03d}.npz'
            with np.load(path) as c:q=c['soft'].astype(np.float64)
            labels=q.argmax(1);values=metrics(counts(labels));rows.append(dict(experiment=tag,completed_source_epoch=epoch,next_training_epoch=epoch+1,center_epoch=center,assignment_epoch=assignment,target_age_epochs=epoch-assignment,images=n,entropy=float(-(q*np.log(np.maximum(q,1e-30))).sum(1).mean()),mean_JS_from_previous_source_epoch=float(js(previous,q).mean()),argmax_change_from_previous_source_epoch=float(np.mean(previous.argmax(1)!=labels)),cluster0=int((labels==0).sum()),cluster1=int((labels==1).sum()),**values));previous=q
            if epoch in [25,26,27]:early[(tag,epoch)]=labels.copy()
    csv_write(ROOT/'semantic_trajectory.csv',rows)
    rng=np.random.default_rng(11);weights=rng.multinomial(n,np.full(n,1/n),size=200);paired=[]
    for epoch in [25,26,27]:
        before=metrics(counts(early['C08',epoch]));after=metrics(counts(early['C10',epoch]));bootstrap={k:[] for k in before}
        for w in weights:
            a=metrics(counts(early['C08',epoch],w));b=metrics(counts(early['C10',epoch],w))
            for k in before:bootstrap[k].append(b[k]-a[k])
        for k in before:
            lo,hi=np.quantile(bootstrap[k],[.025,.975]);paired.append(dict(target_epoch=epoch,metric=k,C08=before[k],C10=after[k],delta=after[k]-before[k],ci_low=float(lo),ci_high=float(hi),bootstrap=200))
    csv_write(ROOT/'early_paired_associations.csv',paired)
    source={tag:list(csv.DictReader((Path(cfg[key])/'metrics/metrics_epoch.csv').open())) for tag,key in [('C08','control_run'),('C10','source_run')]};trajectory=[];windows=[]
    for a,b in zip(source['C08'],source['C10']):
        assert a['epoch']==b['epoch'];trajectory.append(dict(epoch=int(a['epoch']),C08_val_loss=float(a['val_loss']),C10_val_loss=float(b['val_loss']),C10_minus_C08=float(b['val_loss'])-float(a['val_loss'])))
    for lo,hi in [(1,26),(27,35),(36,50),(51,100)]:
        group=trajectory[lo-1:hi];windows.append(dict(start_epoch=lo,end_epoch=hi,median_val_loss_delta=float(np.median([r['C10_minus_C08'] for r in group])),epochs_lower_C10=sum(r['C10_minus_C08']<0 for r in group),epochs=len(group)))
    csv_write(ROOT/'source_validation_comparison.csv',trajectory);csv_write(ROOT/'source_validation_windows.csv',windows)
    write(ROOT/'source_semantic_labels.json',dict(countries=countries,country_indices=country.tolist(),class_presence_patterns=pattern.tolist(),definition='positive-area original GT boxes, four-bit class presence; country is acquisition proxy'))
    lines=['# 固定中心软目标更新的源语义轨迹','', 'C08/C10各12742张源图、完成轮25—99的实际下一轮目标，所有源顺序相同；仅复用保存的目标与元数据。正式C10选26轮，接收q25，尚未接收新增赋值；轨迹分析不改变选权、不测试替代权重AP。','', '|目标轮|指标|C08|C10|C10−C08|配对图像bootstrap95%区间|','|---|---|---:|---:|---:|---|']
    for r in paired:lines.append(f"|{r['target_epoch']}|{r['metric']}|{r['C08']:.6f}|{r['C10']:.6f}|{r['delta']:+.6f}|[{r['ci_low']:+.6f},{r['ci_high']:+.6f}]|")
    lines+=['', '|源训练窗口|源验证loss差中位数/C10−C08|C10更低轮数|','|---|---:|---:|']
    for r in windows:lines.append(f"|{r['start_epoch']}—{r['end_epoch']}|{r['median_val_loss_delta']:+.6f}|{r['epochs_lower_C10']}/{r['epochs']}|")
    lines+=['','25轮目标是共同起点；26/27轮是预设早期干预目标，q27用于同28轮源EMA对照。其后轨迹包含表示与目标反馈。country关联不是域真值，类别CMI不是有害梯度真值，q argmax可能丢失软目标信息；200次图像bootstrap为未校正多重比较的描述性区间。后期代理变化不能解释26轮正式AP。','', '结果与round28同28轮源探针对照合并后再决定机制，不据单个代理或目标变化启动Teacher/可靠性/均衡或日程网格。']
    (ROOT/'诊断结果.md').write_text('\n'.join(lines)+'\n');write(ROOT/'completion.json',dict(complete=True,source_only=True,images_per_model=n,target_epochs=75,model_forward_passes=0,new_feature_extractions=0,new_GPU_jobs=0,bootstrap=200,seed=11,unseen_AP_read=False))
    print('SEMANTIC_TRAJECTORY_COMPLETE',windows,flush=True)


if __name__=='__main__':main()
