"""C09 fixed first50 source audit, without reading current best or test AP."""
import csv,json
from pathlib import Path
import numpy as np
from common import ROOT,read,write,csv_write,experiments


def main():
    folder=experiments()['C09'];baseline=experiments()['C08'];cfg=read(folder/'run_config.json');old=read(baseline/'run_config.json')
    assert not (ROOT/'C09/completion.json').exists()
    assert read(ROOT/'implementation_verification.json')['passed']
    for key in ['epochs','seed','total_batch_size','input_shape','detection_weight','adversarial_weight','triplet_weight','temperature','temperature_mode','warmup_epochs','refresh_interval','online_target_update_rate','online_feature_model','best_criterion']:assert cfg[key]==old[key],key
    assert not cfg['conditional_enabled'] and cfg['online_style_region']=='GT_box_union_background_complement'
    metrics=list(csv.DictReader((folder/'metrics/metrics_epoch.csv').open()))[:50];audits=[json.loads(x) for x in (folder/'epoch_audit.jsonl').read_text().splitlines()][:50]
    assert len(metrics)==len(audits)==50 and [int(r['epoch']) for r in metrics]==list(range(1,51))
    reference_metrics=list(csv.DictReader((baseline/'metrics/metrics_epoch.csv').open()))[:50]
    assert all(a['val_loss']==b['val_loss'] for a,b in zip(metrics[:25],reference_metrics[:25]))
    assert all(r['images_seen']==12742 and r['validation_images']==1592 and r['discriminator_updates']==[1062] and r['triplet_enabled'] for r in audits)
    assert cfg['image_head_pre_step'] and all(r['image_head_pre_updates']==(0 if r['epoch']<=25 else 1062) for r in audits)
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
    import gc,torch
    from verify_startup import equal
    snap=folder/'refresh_snapshots';ref_snap=baseline/'refresh_snapshots'
    a=torch.load(snap/'epoch_025_before.pt',map_location='cpu')
    b=torch.load(ref_snap/'epoch_025_before.pt',map_location='cpu')
    for key in ['model','ema','ema_updates','optimizer','discriminators','critic_optimizers','global_step','latent_domain','torch_rng','cuda_rng','numpy_rng','python_rng']:
        assert equal(a[key],b[key]),f'first25 {key}'
    initial_head=a['discriminators'][0]
    bn25={k:int(v) for k,v in initial_head.items() if k.endswith('num_batches_tracked')}
    adam25={int(v['step']) for v in a['critic_optimizers'][0]['state'].values()}
    del a,b;gc.collect()
    fixed=torch.load(snap/'epoch_045_before.pt',map_location='cpu')
    bn45={k:int(v) for k,v in fixed['discriminators'][0].items() if k.endswith('num_batches_tracked')}
    adam45={int(v['step']) for v in fixed['critic_optimizers'][0]['state'].values()}
    assert bn25 and all(bn45[k]-v==20*1062 for k,v in bn25.items())
    assert adam25=={25*1062} and adam45=={(45+20)*1062}
    assert fixed['global_step']==45*1062 and fixed['ema_updates']==45*1062
    del fixed,initial_head;gc.collect()
    with np.load(snap/'fixed_scaler.npz') as a,np.load(ref_snap/'fixed_scaler.npz') as b:
        assert all(np.array_equal(a[k],b[k]) for k in ['mean','scale'])
    protocol=dict(passed=True,prefix_epochs=50,first25_full_state_equal_C08=True,extra_head_steps_by_epoch_verified=True,
        cumulative_extra_head_updates_through50=sum(r['image_head_pre_updates'] for r in audits),
        detached_feature_target_and_BN_restore_implementation=str(ROOT/'implementation_verification.json'),
        saved_state_epoch45=dict(joint_updates=45*1062,extra_head_updates=20*1062,head_Adam_steps=next(iter(adam45)),BN_running_updates_between25_and45=20*1062,Student_and_EMA_steps=45*1062),
        fixed_S0_T0_and_weights=True,source_only=True,current_best_read=False,unseen_ap_read=False,new_GPU_jobs=0)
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
            rows.append(dict(experiment='C09',epoch=epoch,mean_entropy=float(-(q*np.log(q.clip(1e-30))).sum(1).mean()),mean_js=float(js.mean()),cluster0=int((c['hard']==0).sum()),cluster1=int((c['hard']==1).sum())));previous=q.copy()
    with np.load(baseline/'domain_cache/epoch_000.npz') as c:previous=c['soft'].astype(float)
    for epoch in [25,35,45]:
        with np.load(baseline/'domain_cache'/f'epoch_{epoch:03d}.npz') as c:
            q=c['soft'].astype(float);mid=(previous+q)/2;js=.5*((previous*np.log(previous.clip(1e-30)/mid.clip(1e-30))).sum(1)+(q*np.log(q.clip(1e-30)/mid.clip(1e-30))).sum(1))
            rows.append(dict(experiment='C08',epoch=epoch,mean_entropy=float(-(q*np.log(q.clip(1e-30))).sum(1).mean()),mean_js=float(js.mean()),cluster0=int((c['hard']==0).sum()),cluster1=int((c['hard']==1).sum())));previous=q.copy()
    summaries=[]
    reference_audits=[json.loads(x) for x in (baseline/'epoch_audit.jsonl').read_text().splitlines()][:50]
    for tag,items in [('C08',reference_audits),('C09',audits)]:
        for label,lo,hi in [('before_refresh',1,25),('after025',26,35),('after035',36,45),('after045',46,50)]:
            g=[g for r in items[lo-1:hi] for g in r['gradient_checks'] if g['detection']>0 and g['domain']>0]
            assert g
            summaries.append(dict(experiment=tag,window=label,probes=len(g),weighted_domain_detection_norm_median=float(np.median([x['domain']/x['detection'] for x in g])),domain_detection_cosine_median=float(np.median([x['domain_det_cosine'] for x in g])),negative_cosine_fraction=float(np.mean([x['domain_det_cosine']<0 for x in g]))))
    gradients=[g for r in audits for g in r['gradient_checks'] if g['detection']>0 and g['domain']>0]
    assert all(np.isfinite(g['domain']) and np.isfinite(g['domain_det_cosine']) for g in gradients)
    best=min(metrics,key=lambda r:float(r['val_loss']));out=ROOT/'C09';out.mkdir(exist_ok=True);csv_write(out/'refresh_comparison.csv',rows);csv_write(out/'source_validation.csv',metrics);write(out/'gradient_checks.json',gradients)
    csv_write(out/'gradient_comparison.csv',summaries)
    csv_write(out/'source_validation_comparison.csv',[dict(experiment=tag,epoch=int(r['epoch']),source_val_loss=float(r['val_loss'])) for tag,items in [('C08',reference_metrics),('C09',metrics)] for r in items])
    text=f"# C09第50轮源核验\n\n背景域描述、固定S0/T0、初始目标/FAB分组、25/35/45刷新特征/目标与首batch路由核验通过；首次刷新前25轮源验证loss与C08逐轮完全一致。前50轮源验证最低在{best['epoch']}轮，loss={float(best['val_loss']):.9f}，不代替最终选权。保持完整100轮及标准评估链，不读取测试AP或当前best。\n"
    text+=f"\n前25轮完整Student/EMA/图像头/优化器/RNG/目标与C08逐项相同。26—50轮每批额外一次detached图像头预优化，共{protocol['cumulative_extra_head_updates_through50']}次；固定45轮快照中头Adam为{next(iter(adam45))}次，25—45轮BN运行统计仅增加{20*1062}次，Student/EMA保持每批一次。原S0/T0及权重保持。\n"
    write(out/'protocol_verification.json',protocol)
    (out/'节点结论.md').write_text(text);write(out/'completion.json',dict(complete=True,prefix_epochs=50,source_only=True,first25_source_losses_exactly_equal_C08=True,original_global_DANN_verified=True,background_mask_counts_match_independent_diagnosis=True,training_modified=False,unseen_ap_read=False,new_gpu_jobs=0,decision='continue unchanged to100'))
    print('C09_EPOCH050_AUDIT_PASS',flush=True)


if __name__=='__main__':main()
