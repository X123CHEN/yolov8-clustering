"""C08 fixed first50 source audit, without reading current best or test AP."""
import csv,json
from pathlib import Path
import numpy as np
from common import ROOT,read,write,csv_write,experiments


def main():
    folder=experiments()['C08'];baseline=experiments()['M04'];cfg=read(folder/'run_config.json');old=read(baseline/'run_config.json')
    assert not (ROOT/'C08/completion.json').exists()
    assert read(ROOT/'implementation_verification.json')['passed']
    for key in ['epochs','seed','total_batch_size','input_shape','detection_weight','adversarial_weight','triplet_weight','temperature','temperature_mode','warmup_epochs','refresh_interval','online_target_update_rate','online_feature_model','best_criterion']:assert cfg[key]==old[key],key
    assert not cfg['conditional_enabled'] and cfg['online_style_region']=='GT_box_union_background_complement'
    metrics=list(csv.DictReader((folder/'metrics/metrics_epoch.csv').open()))[:50];audits=[json.loads(x) for x in (folder/'epoch_audit.jsonl').read_text().splitlines()][:50]
    assert len(metrics)==len(audits)==50 and [int(r['epoch']) for r in metrics]==list(range(1,51))
    reference_metrics=list(csv.DictReader((baseline/'metrics/metrics_epoch.csv').open()))[:50]
    assert all(a['val_loss']==b['val_loss'] for a,b in zip(metrics[:25],reference_metrics[:25]))
    assert all(r['images_seen']==12742 and r['validation_images']==1592 and r['discriminator_updates']==[1062] and r['triplet_enabled'] for r in audits)
    assert all(r['alpha_domain']==cfg['adversarial_weight'] and r.get('conditional_weight',0)==0 for r in audits)
    import sys
    sys.path.insert(0,str(ROOT/'source_snapshot'))
    from new_experiments.component_ablation.discriminator import dann_coefficient
    assert all(g['grl_coeff']==dann_coefficient(g['step'],100*1062) and np.isfinite(g['detection']) and g['detection']>0 for r in audits for g in r['gradient_checks'])
    with np.load(folder/'domain_cache/epoch_000.npz') as a,np.load(baseline/'domain_cache/epoch_000.npz') as b:
        for key in ['centers','hard','soft','distances']:assert np.array_equal(a[key],b[key])
        initial_hard=a['hard'].copy();previous=a['soft'].copy()
    counts=np.load(folder/'domain_cache/background_mask_counts.npy')
    with np.load(ROOT.parent/'round19_foreground_background_domain_diagnosis_20261109/M04/region_metadata.npz') as region:assert np.array_equal(counts,region['background_cells'])
    rows=[]
    for epoch in [25,35,45]:
        snap=folder/'refresh_snapshots';assert (snap/f'epoch_{epoch:03d}_before.pt').exists() and (snap/f'epoch_{epoch:03d}_after.pt').exists()
        f=np.load(snap/f'epoch_{epoch:03d}_source_features.npy');assert f.shape==(12742,256)
        with np.load(folder/'domain_cache'/f'epoch_{epoch:03d}.npz') as c:
            assert float(c['temperature'])==cfg['temperature'] and float(c['target_update_rate'])==1.
            d=np.stack([np.square(f-center).sum(1) for center in c['centers']],1);assert np.allclose(d,c['distances'],atol=1e-9,rtol=1e-10)
            z=-d/cfg['temperature'];q=np.exp(z-z.max(1,keepdims=True));q/=q.sum(1,keepdims=True);assert np.allclose(c['soft'],q.astype(np.float32),atol=1e-7)
            record=read(snap/f'epoch_{epoch+1:03d}_first_batch_triplets.json');ids=np.asarray(record['image_indices']);assert np.array_equal(np.asarray(record['initial_domains']),initial_hard[ids]);assert np.array_equal(np.asarray(record['online_soft'],dtype=np.float32),c['soft'][ids])
            p=previous.astype(float);q=c['soft'].astype(float);mid=(p+q)/2;js=.5*((p*np.log(p.clip(1e-30)/mid.clip(1e-30))).sum(1)+(q*np.log(q.clip(1e-30)/mid.clip(1e-30))).sum(1))
            rows.append(dict(experiment='C08',epoch=epoch,mean_entropy=float(-(q*np.log(q.clip(1e-30))).sum(1).mean()),mean_js=float(js.mean()),cluster0=int((c['hard']==0).sum()),cluster1=int((c['hard']==1).sum())));previous=q.copy()
    with np.load(baseline/'domain_cache/epoch_000.npz') as c:previous=c['soft'].astype(float)
    for epoch in [25,35,45]:
        with np.load(baseline/'domain_cache'/f'epoch_{epoch:03d}.npz') as c:
            q=c['soft'].astype(float);mid=(previous+q)/2;js=.5*((previous*np.log(previous.clip(1e-30)/mid.clip(1e-30))).sum(1)+(q*np.log(q.clip(1e-30)/mid.clip(1e-30))).sum(1))
            rows.append(dict(experiment='M04',epoch=epoch,mean_entropy=float(-(q*np.log(q.clip(1e-30))).sum(1).mean()),mean_js=float(js.mean()),cluster0=int((c['hard']==0).sum()),cluster1=int((c['hard']==1).sum())));previous=q.copy()
    summaries=[]
    reference_audits=[json.loads(x) for x in (baseline/'epoch_audit.jsonl').read_text().splitlines()][:50]
    for tag,items in [('M04',reference_audits),('C08',audits)]:
        for label,lo,hi in [('before_refresh',1,25),('after025',26,35),('after035',36,45),('after045',46,50)]:
            g=[g for r in items[lo-1:hi] for g in r['gradient_checks'] if g['detection']>0 and g['domain']>0]
            assert g
            summaries.append(dict(experiment=tag,window=label,probes=len(g),weighted_domain_detection_norm_median=float(np.median([x['domain']/x['detection'] for x in g])),domain_detection_cosine_median=float(np.median([x['domain_det_cosine'] for x in g])),negative_cosine_fraction=float(np.mean([x['domain_det_cosine']<0 for x in g]))))
    gradients=[g for r in audits for g in r['gradient_checks'] if g['detection']>0 and g['domain']>0]
    assert all(np.isfinite(g['domain']) and np.isfinite(g['domain_det_cosine']) for g in gradients)
    best=min(metrics,key=lambda r:float(r['val_loss']));out=ROOT/'C08';out.mkdir(exist_ok=True);csv_write(out/'refresh_comparison.csv',rows);csv_write(out/'source_validation.csv',metrics);write(out/'gradient_checks.json',gradients)
    csv_write(out/'gradient_comparison.csv',summaries)
    csv_write(out/'source_validation_comparison.csv',[dict(experiment=tag,epoch=int(r['epoch']),source_val_loss=float(r['val_loss'])) for tag,items in [('M04',reference_metrics),('C08',metrics)] for r in items])
    text=f"# C08第50轮源核验\n\n背景域描述、固定S0/T0、初始目标/FAB分组、25/35/45刷新特征/目标与首batch路由核验通过；首次刷新前25轮源验证loss与M04逐轮完全一致。前50轮源验证最低在{best['epoch']}轮，loss={float(best['val_loss']):.9f}，不代替最终选权。保持完整100轮及标准评估链，不读取测试AP或当前best。\n"
    (out/'节点结论.md').write_text(text);write(out/'completion.json',dict(complete=True,prefix_epochs=50,source_only=True,first25_source_losses_exactly_equal_M04=True,original_global_DANN_verified=True,background_mask_counts_match_independent_diagnosis=True,training_modified=False,unseen_ap_read=False,new_gpu_jobs=0,decision='continue unchanged to100'))
    print('C08_EPOCH050_AUDIT_PASS',flush=True)


if __name__=='__main__':main()
