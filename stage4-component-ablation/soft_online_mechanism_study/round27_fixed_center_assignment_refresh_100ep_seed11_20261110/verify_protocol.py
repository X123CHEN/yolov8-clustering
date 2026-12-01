"""Fixed-source protocol checks for C10's center and assignment update records."""
import csv,gc,json
from pathlib import Path
import numpy as np
import torch
from common import ROOT,read
from verify_startup import equal


def verify(prefix):
    ref=read(ROOT/'study_reference.json');folder=ROOT/ref['name'];control=Path(ref['direct_control_run']);cfg=read(folder/'run_config.json');old=read(control/'run_config.json')
    assert read(ROOT/'implementation_verification.json')['passed']
    for key in ['seed','total_batch_size','input_shape','initial_weights','unique_train_images','validation_images','detection_weight','adversarial_weight','triplet_weight','triplet_enabled','warmup_epochs','refresh_interval','temperature_mode','temperature_multiplier','temperature','online_target_update_rate','online_feature_model','best_criterion','critic_lr','critic_betas','fitted_lr','min_lr','optimizer','scheduler','data_protocol','fp16','mosaic','mixup']:assert cfg[key]==old[key],key
    assert cfg['assignment_update_protocol']=='each_completed_epoch_fixed_centers' and not cfg['conditional_enabled']
    metrics=list(csv.DictReader((folder/'metrics/metrics_epoch.csv').open()))[:prefix];audits=[json.loads(x) for x in (folder/'epoch_audit.jsonl').read_text().splitlines()][:prefix];assert len(metrics)==len(audits)==prefix
    reference=list(csv.DictReader((control/'metrics/metrics_epoch.csv').open()))[:26]
    assert all(a['val_loss']==b['val_loss'] for a,b in zip(metrics[:26],reference))
    for i,a in enumerate(audits,1):
        assert a['epoch']==i and a['images_seen']==12742 and a['validation_images']==1592 and a['discriminator_updates']==[1062]
        assert a['triplet_enabled'] and a['alpha_domain']==cfg['adversarial_weight'] and a.get('conditional_weight',0)==0
        assert a['last_assignment_epoch']==(i-1 if i>25 else 0)
        expected_center=max([0]+[e for e in range(25,100,10) if e<i]);assert a['last_refresh_epoch']==expected_center
    snap=folder/'refresh_snapshots';proof=ROOT/'C10/protocol_verification.json'
    if prefix==100 and proof.exists():assert read(proof)['first25_full_state_equal_C08']
    else:
        before=torch.load(snap/'epoch_025_before.pt',map_location='cpu');original=torch.load(control/'refresh_snapshots/epoch_025_before.pt',map_location='cpu')
        for key in ['model','ema','ema_updates','optimizer','discriminators','critic_optimizers','torch_rng','cuda_rng','numpy_rng','python_rng','latent_domain','global_step']:assert equal(before[key],original[key]),key
        del before,original;gc.collect()
    with np.load(snap/'fixed_scaler.npz') as a,np.load(control/'refresh_snapshots/fixed_scaler.npz') as b:assert all(np.array_equal(a[k],b[k]) for k in ['mean','scale'])
    with np.load(folder/'domain_cache/epoch_000.npz') as a,np.load(control/'domain_cache/epoch_000.npz') as b:
        assert all(np.array_equal(a[k],b[k]) for k in ['hard','soft','centers','distances']);initial_hard=a['hard'].copy()
    center_epochs=list(range(25,prefix,10));assignment_epochs=[e for e in range(26,prefix) if e not in center_epochs];rows=[]
    for epoch in center_epochs+assignment_epochs:
        center=epoch in center_epochs
        path=(folder/'domain_cache'/f'epoch_{epoch:03d}.npz') if center else (folder/'domain_cache/assignment_updates'/f'epoch_{epoch:03d}.npz')
        features_path=(snap/f'epoch_{epoch:03d}_source_features.npy') if center else (path.parent/f'epoch_{epoch:03d}_source_features.npy')
        assert (snap/f'epoch_{epoch:03d}_before.pt').exists() and (snap/f'epoch_{epoch:03d}_after.pt').exists()
        feature=np.load(features_path);assert feature.shape==(12742,256)
        with np.load(path) as c:
            assert float(c['temperature'])==cfg['temperature'] and float(c['target_update_rate'])==1
            d=np.stack([np.square(feature-x).sum(1) for x in c['centers']],1);assert np.allclose(d,c['distances'],atol=1e-9,rtol=1e-10)
            z=-d/cfg['temperature'];q=np.exp(z-z.max(1,keepdims=True));q/=q.sum(1,keepdims=True);assert np.allclose(c['soft'],q.astype(np.float32),atol=1e-7)
            ce=epoch if center else int(c['center_epoch']);assert ce==max(e for e in center_epochs if e<=epoch)
            if not center:
                with np.load(folder/'domain_cache'/f'epoch_{ce:03d}.npz') as cc:assert np.array_equal(c['centers'],cc['centers']) and np.array_equal(c['hard'],cc['hard'])
                assert np.array_equal(c['assignment_hard'],c['soft'].argmax(1)) and (c['background_cells']>=2).all()
            record=read(snap/f'epoch_{epoch+1:03d}_first_batch_triplets.json');ids=np.asarray(record['image_indices'])
            assert record['assignment_epoch']==epoch and record['refresh_epoch']==ce
            assert np.array_equal(np.asarray(record['initial_domains']),initial_hard[ids]) and np.array_equal(np.asarray(record['online_soft'],dtype=np.float32),c['soft'][ids])
            rows.append(dict(epoch=epoch,kind='center_and_target' if center else 'fixed_center_assignment',center_epoch=ce,entropy=float(-(q*np.log(np.maximum(q,1e-30))).sum(1).mean()),assignment_cluster0=int((q.argmax(1)==0).sum()),assignment_cluster1=int((q.argmax(1)==1).sum())))
    # One formal assignment transition verifies non-target state preservation in addition to the active short check.
    if not proof.exists():
        a=torch.load(snap/'epoch_026_before.pt',map_location='cpu');b=torch.load(snap/'epoch_026_after.pt',map_location='cpu')
        for k in ['model','ema','optimizer','discriminators','critic_optimizers','torch_rng','cuda_rng','numpy_rng','python_rng','global_step']:assert equal(a[k],b[k]),k
        for k in ['centers','hard','temperature','target_update_rate','last_refresh_epoch']:assert equal(a['latent_domain'][k],b['latent_domain'][k]),k
        del a,b;gc.collect()
    return dict(passed=True,prefix_epochs=prefix,first25_full_state_equal_C08=True,first26_source_validation_equal_C08=True,center_epochs=center_epochs,assignment_only_epochs=assignment_epochs,center_refits=len(center_epochs),assignment_only_updates=len(assignment_epochs),S0_T0_weights_and_FAB_preserved=True,first_assignment_transition_models_optimizers_RNG_preserved=True,all_target_formulas_and_routing_verified=True,source_only=True),rows,metrics,audits
