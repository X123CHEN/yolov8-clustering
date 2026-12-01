"""Fixed source-only first-50 audit; no test AP, GPU, or live weight reads."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
MECHANISM=ROOT.parent
STUDY=MECHANISM/'semantic_conditional_study_20261106'
REFERENCE=MECHANISM/'round13_roi_adversarial_warmup_100ep_seed11_20261108/C05_online_roi_grl_warm25'
RUNS={'C07':ROOT/'C07_online_roi_local_grl_warm25','C05':REFERENCE}


def read(path):return json.loads(path.read_text())


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def csv_write(path,rows):
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def inspect_run(tag):
    folder=RUNS[tag];cfg=read(folder/'run_config.json');reference=read(REFERENCE/'run_config.json')
    metrics=list(csv.DictReader((folder/'metrics/metrics_epoch.csv').open()))[:50]
    audits=[json.loads(line) for line in (folder/'epoch_audit.jsonl').read_text().splitlines()][:50]
    assert len(metrics)==len(audits)==50,'first 50 completed metrics/audits required'
    assert [int(r['epoch']) for r in metrics]==[r['epoch'] for r in audits]==list(range(1,51))
    assert cfg['epochs']==100 and cfg['seed']==11 and cfg['total_batch_size']==12 and cfg['input_shape']==[640,640]
    for key in ['initial_weights','unique_train_images','validation_images','detection_weight','adversarial_weight',
                'triplet_weight','triplet_enabled','warmup_epochs','refresh_interval','temperature_mode',
                'temperature_multiplier','temperature','online_target_update_rate','online_feature_model',
                'best_criterion','critic_lr','critic_betas','conditional_adversarial_weight','conditional_head_parameters',
                'fitted_lr','min_lr','optimizer','scheduler','data_protocol','fp16','mosaic','mixup']:
        assert cfg[key]==reference[key],key
    assert cfg['online_feature_model']=='student' and cfg['temperature_mode']=='fixed'
    assert cfg['warmup_epochs']==25 and cfg['refresh_interval']==10 and cfg['online_target_update_rate']==1.
    if tag!='C01':assert read(folder.parent/'implementation_verification.json')['passed']
    assert ('four constant zeros' if tag=='C02' else 'GT onehot') in cfg['conditional_head']
    if tag=='C03':assert cfg['conditional_roi_target']=='initial_source_soft_cache_epoch000'
    if tag=='C04':assert cfg['conditional_head_pre_steps']==1
    if tag in ['C05','C07']:
        assert cfg['conditional_feature_warmup_epochs']==25
        assert all(r['conditional_input_detached']==(r['epoch']<=25) for r in audits)
        assert all(g['conditional']==0 for r in audits[:25] for g in r['gradient_checks'])
        assert all(r['conditional_weight']==cfg['conditional_adversarial_weight'] and r['alpha_domain']==cfg['adversarial_weight'] for r in audits)
        assert all(r['images_seen']==12742 and r['validation_images']==1592 and r['discriminator_updates']==[1062] and r['triplet_enabled'] for r in audits)
        assert all(g['detection']>0 and np.isfinite(g['detection']) for r in audits for g in r['gradient_checks'])
        assert all(any(g['fab']>0 for g in r['gradient_checks']) for r in audits)
        assert all(g['conditional_grl_coeff']==0 for r in audits[:25] for g in r['gradient_checks'])
        if tag=='C05':assert all(g['conditional_grl_coeff']==g['grl_coeff'] and g['conditional']>0 for r in audits[25:] for g in r['gradient_checks'])
        else:
            import sys
            sys.path.insert(0,str(ROOT/'source_snapshot'))
            from new_experiments.component_ablation.class_conditional import roi_adversarial_coefficient
            from new_experiments.component_ablation.discriminator import dann_coefficient
            assert cfg['conditional_grl_schedule']=='dann_gamma10_since_roi_activation_remaining_steps'
            for r in audits:
                for g in r['gradient_checks']:
                    assert g['grl_coeff']==dann_coefficient(g['step'],100*1062)
                    expected=roi_adversarial_coefficient(g['step'],100*1062,25*1062)
                    assert g['conditional_grl_coeff']==expected
                    if r['epoch']>25:assert (g['conditional']>0)==(expected>0)
            onset=next(g for r in audits for g in r['gradient_checks'] if g['step']==25*1062)
            assert onset['epoch']==26 and onset['conditional_grl_coeff']==0 and onset['conditional']==0 and onset['grl_coeff']>.84
    assert read(folder/'domain_cache/image_index.json')==read(STUDY/'image_index.json')
    with np.load(folder/'domain_cache/epoch_000.npz') as a,np.load(REFERENCE/'domain_cache/epoch_000.npz') as b:
        for key in ['centers','hard','soft','distances']:assert np.array_equal(a[key],b[key]),key
        previous={k:a[k].copy() for k in ['centers','hard','soft']};initial=a['soft'].copy()
    if tag=='C03':assert np.array_equal(initial,np.load(folder/'roi_initial_soft.npy'))
    refreshes=[];snapshots=[]
    for epoch in [25,35,45]:
        with np.load(folder/'domain_cache'/f'epoch_{epoch:03d}.npz') as cache:
            centers,hard,soft,distance=[cache[k].copy() for k in ['centers','hard','soft','distances']]
            assert float(cache['temperature'])==cfg['temperature'] and float(cache['target_update_rate'])==1.
        z=-distance/cfg['temperature'];expected=np.exp(z-z.max(1,keepdims=True));expected/=expected.sum(1,keepdims=True)
        assert np.allclose(soft,expected.astype(np.float32),atol=1e-7) and np.array_equal(hard,distance.argmin(1))
        snap=folder/'refresh_snapshots'
        before=snap/f'epoch_{epoch:03d}_before.pt';after=snap/f'epoch_{epoch:03d}_after.pt'
        assert before.is_file() and after.is_file()
        features=np.load(snap/f'epoch_{epoch:03d}_source_features.npy',mmap_mode='r')
        assert features.shape==(12742,256)
        recomputed=np.stack([np.square(features-c).sum(1) for c in centers],axis=1)
        assert np.allclose(recomputed,distance,atol=1e-9,rtol=1e-10)
        with np.load(snap/f'epoch_{epoch:03d}_kmeans.npz') as fit:
            assert np.allclose(fit['centers'],centers) or np.allclose(fit['centers'][::-1],centers)
        record=read(snap/f'epoch_{epoch+1:03d}_first_batch_triplets.json');ids=np.asarray(record['image_indices'])
        assert record['epoch']==epoch+1 and record['refresh_epoch']==epoch
        assert np.array_equal(np.asarray(record['online_soft'],dtype=np.float32),soft[ids])
        if tag=='C03':
            assert record['roi_target_origin']=='initial_source_soft_cache_epoch000'
            assert np.array_equal(np.asarray(record['roi_soft'],dtype=np.float32),initial[ids])
        p=previous['soft'].astype(np.float64);q=soft.astype(np.float64);mid=(p+q)/2
        divergence=.5*((p*np.log(np.maximum(p,1e-30)/np.maximum(mid,1e-30))).sum(1)+
                       (q*np.log(np.maximum(q,1e-30)/np.maximum(mid,1e-30))).sum(1))
        refreshes.append(dict(experiment=tag,epoch=epoch,temperature=cfg['temperature'],
            mean_entropy=float(-(soft*np.log(np.maximum(soft,1e-30))).sum(1).mean()),
            mean_js_from_previous=float(divergence.mean()),hard_change=float(np.mean(hard!=previous['hard'])),
            center_shift=float(np.linalg.norm(centers-previous['centers'])/max(np.linalg.norm(previous['centers']),1e-12)),
            cluster0=int((hard==0).sum()),cluster1=int((hard==1).sum())))
        snapshots.append(dict(epoch=epoch,before=str(before),after=str(after),
            saved_features_reproduce_distances=True,full_centers_match_fit=True,batch_targets_verified=True))
        previous=dict(centers=centers,hard=hard,soft=soft)
    if tag=='C04':
        assert all(0<r['conditional_pre_updates']<=1062 for r in audits)
        state=torch.load(folder/'refresh_snapshots/epoch_045_after.pt',map_location='cpu')
        extra=sum(r['conditional_pre_updates'] for r in audits[:45])
        assert all(int(v['step'])==2*extra for v in state['conditional_optimizer']['state'].values())
        del state
    if tag in ['C05','C07']:
        state=torch.load(folder/'refresh_snapshots/epoch_025_before.pt',map_location='cpu')
        assert state['global_step']==25*1062
        assert state['conditional_optimizer']['state']
        assert all(int(v['step'])==state['global_step'] for v in state['conditional_optimizer']['state'].values())
        assert all(int(v['step'])==state['global_step'] for opt in state['critic_optimizers'] for v in opt['state'].values())
        del state
    best=min(metrics,key=lambda r:float(r['val_loss']));best_epoch=int(best['epoch'])
    gradients=[g for row in audits for g in row['gradient_checks'] if g['grl_coeff']>0 and g['detection']>0]
    groups=[('before_first_refresh',1,25),('after_refresh025',26,35),('after_refresh035',36,45),
            ('after_refresh045',46,50),('prefix_selected_trajectory',1,best_epoch)]
    gradient_rows=[]
    for label,lo,hi in groups:
        group=[g for g in gradients if lo<=g['epoch']<=hi]
        for loss,cosine in [('domain','domain_det_cosine'),('conditional','conditional_detection_cosine')]:
            available=[g for g in group if g[loss]>0 and cosine in g]
            if not available:
                assert tag in ['C05','C07'] and loss=='conditional' and hi<=25
                gradient_rows.append(dict(experiment=tag,window=label,epoch_start=lo,epoch_end=hi,loss=loss,probes=len(group),weighted_domain_detection_norm_median=0.,cosine_median=None,negative_cosine_fraction=None))
                continue
            values=np.asarray([g[cosine] for g in available]);ratios=np.asarray([g[loss]/g['detection'] for g in available])
            assert np.isfinite(values).all() and np.isfinite(ratios).all()
            gradient_rows.append(dict(experiment=tag,window=label,epoch_start=lo,epoch_end=hi,loss=loss,probes=len(available),
                weighted_domain_detection_norm_median=float(np.median(ratios)),cosine_median=float(np.median(values)),
                negative_cosine_fraction=float(np.mean(values<0))))
    source=[dict(experiment=tag,epoch=int(r['epoch']),val_detection_loss=float(r['val_loss']),
        conditional_loss=float(audits[i]['conditional_loss']),conditional_pre_updates=int(audits[i].get('conditional_pre_updates',0)),
        conditional_pre_loss=audits[i].get('conditional_pre_loss')) for i,r in enumerate(metrics)]
    return dict(experiment=tag,prefix_epochs=50,source_only=True,verification_passed=True,unseen_ap_read=False,
        config_path=str(folder/'run_config.json'),prefix_source_validation_min_epoch=best_epoch,
        prefix_source_validation_min_loss=float(best['val_loss']),prefix_selected_refreshes=[e for e in [25,35,45] if e<best_epoch],
        refreshes=refreshes,snapshots=snapshots,gradients=gradient_rows,source_trajectory=source,
        snapshot_weight_tensor_comparison='scheduled for full final verification; this node checks caches, origin, fit, trace and C04 optimizer counts')


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,r))+' |' for r in rows])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--experiment',choices=['C07'],required=True)
    args=parser.parse_args();torch.set_num_threads(2)
    ref_path=MECHANISM/'round13_roi_adversarial_warmup_100ep_seed11_20261108/C05/analysis.json'
    if ref_path.exists():reference=read(ref_path)
    else:reference=inspect_run('C05');write(ref_path,reference)
    candidate=reference if args.experiment=='C05' else inspect_run(args.experiment)
    output=ROOT/args.experiment;output.mkdir(exist_ok=True)
    assert not (output/'completion.json').exists(),'Keep completed outputs; reproduce in a fresh batch copy.'
    data=[candidate] if args.experiment=='C05' else [reference,candidate]
    refreshes=[r for item in data for r in item['refreshes']];gradients=[r for item in data for r in item['gradients']]
    csv_write(output/'refresh_comparison.csv',refreshes);csv_write(output/'gradient_comparison.csv',gradients)
    csv_write(output/'source_validation.csv',[r for item in data for r in item['source_trajectory']]);write(output/'analysis.json',candidate)
    lines=[f'# {args.experiment}前50轮源机制核验','',
        '100轮seed11、batch12/640、固定实际T0、Student25/10、目标率1及固定权重符合直接对照协议。只读前50轮源记录、25/35/45轮不可变缓存、源特征与刷新首batch，不读取当前best权重或测试AP。', '',
        f"前50轮最低源验证检测loss位于第{candidate['prefix_source_validation_min_epoch']}轮，loss={candidate['prefix_source_validation_min_loss']:.8f}，经历刷新{candidate['prefix_selected_refreshes']}。这只描述固定前缀，不代替最终100轮选权。",'',
        table(['实验','刷新轮','目标熵','JS/nat','标签变化/%','中心相对位移'],[[r['experiment'],r['epoch'],f"{r['mean_entropy']:.6f}",f"{r['mean_js_from_previous']:.6f}",f"{100*r['hard_change']:.3f}",f"{r['center_shift']:.6f}"] for r in refreshes]),'',
        table(['实验','窗口','分支','探针数','加权域/检测范数中位数','余弦中位数','负余弦比例'],[[r['experiment'],r['window'],r['loss'],r['probes'],f"{r['weighted_domain_detection_norm_median']:.8f}",('n/a' if r['cosine_median'] is None else f"{r['cosine_median']:.8f}"),('n/a' if r['negative_cosine_fraction'] is None else f"{r['negative_cosine_fraction']:.3f}")] for r in gradients]),'',
        'C07核验前25轮ROI输入detach，第26轮首步有效GRL为0，随后按启用后步数累计；图像GRL保持全局；头持续训练，零梯度窗口的余弦为n/a。所有组保留完整刷新快照，权重张量的刷新前后等值在完整训练的final verification执行。','',
        '这些是源轨迹观察，不等于类别保护、可靠性或检测收益。后续刷新不解释更早的所选位置。保持原100轮与既定评估，不按中途AP换方案。']
    (output/'前50轮诊断.md').write_text('\n'.join(lines)+'\n')
    write(output/'completion.json',dict(complete=True,experiment=args.experiment,prefix_epochs=50,source_only=True,
        protocol_verified=True,unseen_ap_read=False,training_modified=False,gpu_used=False))
    print('EPOCH050_SOURCE_AUDIT_COMPLETE',args.experiment,flush=True)


if __name__=='__main__':main()
