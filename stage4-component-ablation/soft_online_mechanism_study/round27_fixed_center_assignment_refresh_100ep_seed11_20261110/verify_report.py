"""Verify C10's preserved M04 protocol, background refresh and standard results."""
import csv,gc
import numpy as np
import torch
from common import ROOT,read,write,csv_write,experiments,CLASSES


def main():
    ref=read(ROOT/'study_reference.json');folder=ROOT/ref['name'];old=experiments()['C08'];cfg=read(folder/'run_config.json');baseline=read(old/'run_config.json')
    from verify_protocol import verify
    proof,update_rows,_,_=verify(100)
    assert proof['center_refits']==8 and proof['assignment_only_updates']==67
    csv_write(ROOT/'all_assignment_updates.csv',sorted(update_rows,key=lambda r:r['epoch']))
    write(ROOT/'full_protocol_verification.json',proof)
    assert read(ROOT/'implementation_verification.json')['passed']
    assert read(folder/'completion.json')['epochs_completed']==100
    for key in ['seed','total_batch_size','input_shape','initial_weights','unique_train_images','validation_images','detection_weight','adversarial_weight','triplet_weight','triplet_enabled','warmup_epochs','refresh_interval','temperature_mode','temperature_multiplier','temperature','online_target_update_rate','online_feature_model','best_criterion','critic_lr','critic_betas','fitted_lr','min_lr','optimizer','scheduler','data_protocol','fp16','mosaic','mixup']:assert cfg[key]==baseline[key],key
    assert not cfg['conditional_enabled'] and cfg['conditional_head_parameters']==0
    assert cfg['online_style_region']=='GT_box_union_background_complement' and cfg['initial_style_region']=='historical_full_image'
    metrics=list(csv.DictReader((folder/'metrics/metrics_epoch.csv').open()));assert [int(r['epoch']) for r in metrics]==list(range(1,101))
    best=read(folder/'best_checkpoint.json');selected=min(metrics,key=lambda r:float(r['val_loss']));assert best['epoch']==int(selected['epoch']) and best['val_loss']==float(selected['val_loss'])
    state=torch.load(folder/'best_training_state.pt',map_location='cpu');weights=torch.load(folder/'best_epoch_weights.pth',map_location='cpu');assert state['epoch']==best['epoch'] and all(torch.equal(state['ema'][k],weights[k]) for k in weights)
    expected_assignment=best['epoch']-1 if best['epoch']>25 else 0
    assert state['last_assignment_epoch']==expected_assignment
    assignment_only=expected_assignment>25 and expected_assignment not in range(25,100,10)
    selected_cache=folder/'domain_cache'/('assignment_updates' if assignment_only else '')/f'epoch_{expected_assignment:03d}.npz'
    with np.load(selected_cache) as c:assert np.array_equal(c['soft'],state['latent_domain']['soft'])
    del state,weights;gc.collect()
    with np.load(folder/'domain_cache/epoch_000.npz') as initial,np.load(old/'domain_cache/epoch_000.npz') as control:
        for k in ['hard','soft','centers','distances']:assert np.array_equal(initial[k],control[k])
        initial_hard=initial['hard'].copy()
    mask_counts=np.load(folder/'domain_cache/background_mask_counts.npy');assert mask_counts.shape==(12742,) and (mask_counts>=2).all()
    for epoch in range(25,100,10):
        snap=folder/'refresh_snapshots';features=np.load(snap/f'epoch_{epoch:03d}_source_features.npy');assert features.shape==(12742,256)
        with np.load(folder/'domain_cache'/f'epoch_{epoch:03d}.npz') as cache:
            assert float(cache['temperature'])==cfg['temperature'] and float(cache['target_update_rate'])==1.
            d=np.stack([np.square(features-c).sum(1) for c in cache['centers']],1);assert np.allclose(d,cache['distances'],atol=1e-9,rtol=1e-10)
            z=-d/cfg['temperature'];q=np.exp(z-z.max(1,keepdims=True));q/=q.sum(1,keepdims=True);assert np.allclose(q.astype(np.float32),cache['soft'],atol=1e-7)
            record=read(snap/f'epoch_{epoch+1:03d}_first_batch_triplets.json');ids=np.asarray(record['image_indices']);assert np.array_equal(np.asarray(record['initial_domains']),initial_hard[ids]);assert np.array_equal(np.asarray(record['online_soft'],dtype=np.float32),cache['soft'][ids])
        before=torch.load(snap/f'epoch_{epoch:03d}_before.pt',map_location='cpu');after=torch.load(snap/f'epoch_{epoch:03d}_after.pt',map_location='cpu')
        for group in ['model','ema']:assert all(torch.equal(before[group][k],after[group][k]) for k in before[group])
        assert before['conditional_head'] is None and after['conditional_head'] is None
        assert after['latent_domain']['last_refresh_epoch']==epoch
        del before,after;gc.collect()
    test=read(folder/'testing/completion.json');ec=read(folder/'testing/evaluation_config.json');bc=read(old/'testing/evaluation_config.json')
    assert test['images']==9433 and test['domains_completed']==7 and not ec['tta']
    for key in ['confidence_mode','confidence','nms_iou','score_threshold','input_shape','letterbox','tta','phi','classes','coordinates','domains','strict_load']:assert ec[key]==bc[key],key
    assert ec['weights']==str(folder/'best_epoch_weights.pth') and read(ROOT/'results/probes/C10/completion.json')['source_only']
    means=[];domains=[];class_rows=[]
    for tag in ['T02','M04','C08','C10']:
        p=experiments()[tag];rows=list(csv.DictReader((p/'testing/summary.csv').open()));assert len(rows)==7 and sum(int(r['images']) for r in rows)==9433
        row=dict(experiment=tag,selected_epoch=read(p/'best_checkpoint.json')['epoch'])
        for split,items in [('all7',rows),('source3',[r for r in rows if r['domain'] in ['India','Japan','United_States']]),('target4',[r for r in rows if r['domain'] not in ['India','Japan','United_States']])]:
            for metric in ['voc_map50','coco_map50','coco_map50_95']:row[split+'_'+metric]=float(np.mean([float(r[metric]) for r in items]))
        means.append(row);domains.extend(dict(r,experiment=tag) for r in rows)
        for r in rows:
            pc=read(p/'testing'/r['domain']/'metrics.json')['voc']['per_class'];class_rows.extend(dict(pc[c],experiment=tag,domain=r['domain'],disease=c) for c in CLASSES)
    csv_write(ROOT/'comparison.csv',means);csv_write(ROOT/'per_domain.csv',domains);csv_write(ROOT/'per_class.csv',class_rows)
    lines=['# C10背景域描述结果','',
        'C10以C08为直接对照，保持中心25/10，仅在中心拟合之间逐源轮更新固定中心下的软目标。初始全图目标、固定S0/T0、FAB初始硬域分组与原图像域对抗保持；没有新增ROI对抗。100轮seed11、最低源验证检测loss选检测EMA、标准单视图七域9433张及源探针核验通过。','',
        '|实验|所选轮|七域AP50/%|源三域/%|未见四域/%|','|---|---|---|---|---|']
    for r in means:lines.append('|'+r['experiment']+'|'+str(r['selected_epoch'])+'|'+ '|'.join(f"{100*r[k+'_voc_map50']:.6f}" for k in ['all7','source3','target4'])+'|')
    lines+=['',f"所选权重经历中心刷新{[e for e in range(25,100,10) if e<best['epoch']]}。背景仅指GT框并集之外，源框几何参与域描述、测试不需GT；不是纯风格分割。单seed、country代理及先前测试集探索限制保持。标准结果与源诊断分开，不按未见AP调参或改选权规则。"]
    lines += ['',f"所选权重经历新增固定中心赋值{[e for e in proof['assignment_only_epochs'] if e<best['epoch']]}；全部8次中心拟合及67次新增赋值核验通过。"]
    (ROOT/'实验结果.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'final_verification.json',dict(passed=True,epochs=100,selected_epoch=best['epoch'],selected_ema_verified=True,images=9433,domains=7,source_probes_complete=True,initial_targets_and_FAB_groups_preserved=True,S0_T0_preserved=True,direct_control='C08',single_change='assignment updates between unchanged center-fit dates; source original background, fixed S0/T0',success=means[-1]['all7_voc_map50']>=.41))
    print('C10_FINAL_VERIFIED',means[-1],flush=True)


if __name__=='__main__':main()
