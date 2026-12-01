"""Verify the full matched control and report all source and seven-domain data."""
import csv
import gc

import numpy as np
import torch

from common import ROOT,CLASSES,experiments,read,write,csv_write


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(map(str,headers))+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def main():
    ref=read(ROOT/'study_reference.json');folder=ROOT/ref['name'];c01=experiments()['C05']
    done=read(folder/'completion.json');config=read(folder/'run_config.json');old=read(c01/'run_config.json')
    assert done['epochs_completed']==100 and not done['smoke_test']
    assert read(ROOT/'implementation_verification.json')['passed']
    for key in ['seed','total_batch_size','input_shape','initial_weights','unique_train_images','validation_images',
                'detection_weight','adversarial_weight','triplet_weight','triplet_enabled','warmup_epochs','refresh_interval',
                'temperature_mode','temperature_multiplier','temperature','online_target_update_rate','online_feature_model',
                'best_criterion','critic_lr','critic_betas','fitted_lr','min_lr','optimizer','scheduler','data_protocol',
                'fp16','mosaic','mixup','conditional_adversarial_weight','conditional_head_parameters']:
        assert config[key]==old[key],key
    assert 'GT onehot' in config['conditional_head']
    assert config['conditional_feature_warmup_epochs']==25
    assert config['conditional_grl_schedule']=='dann_gamma10_since_roi_activation_remaining_steps'
    audits=[__import__('json').loads(line) for line in (folder/'epoch_audit.jsonl').read_text().splitlines()]
    assert len(audits)==100
    assert all(r['conditional_input_detached']==(r['epoch']<=25) for r in audits)
    gradients=[g for r in audits for g in r['gradient_checks']]
    assert all(g['conditional']==0 and g['conditional_grl_coeff']==0 for g in gradients if g['epoch']<=25)
    assert any(g['conditional']>0 for g in gradients if g['epoch']>25)
    import sys
    sys.path.insert(0,str(ROOT/'source_snapshot'))
    from new_experiments.component_ablation.class_conditional import roi_adversarial_coefficient
    for g in gradients:
        expected=roi_adversarial_coefficient(g['step'],100*1062,25*1062)
        assert g['conditional_grl_coeff']==expected
        if g['epoch']>25:assert (g['conditional']>0)==(expected>0)

    metrics=list(csv.DictReader((folder/'metrics/metrics_epoch.csv').open()))
    assert [int(row['epoch']) for row in metrics]==list(range(1,101))
    selected=min(metrics,key=lambda row:float(row['val_loss']));best=read(folder/'best_checkpoint.json')
    assert int(selected['epoch'])==best['epoch'] and float(selected['val_loss'])==best['val_loss']
    state=torch.load(folder/'best_training_state.pt',map_location='cpu')
    assert state['epoch']==best['epoch'] and state['best_val_loss']==best['val_loss']
    ema=torch.load(folder/'best_epoch_weights.pth',map_location='cpu')
    assert state['ema'].keys()==ema.keys() and all(torch.equal(state['ema'][key],ema[key]) for key in ema)
    del state,ema;gc.collect()
    with np.load(folder/'domain_cache/epoch_000.npz') as a,np.load(c01/'domain_cache/epoch_000.npz') as b:
        for key in ['centers','hard','soft','distances']:assert np.array_equal(a[key],b[key])
    for epoch in range(25,100,10):
        with np.load(folder/'domain_cache'/f'epoch_{epoch:03d}.npz') as cache:
            assert float(cache['temperature'])==config['temperature']
            z=-cache['distances']/config['temperature'];q=np.exp(z-z.max(1,keepdims=True));q/=q.sum(1,keepdims=True)
            assert np.allclose(cache['soft'],q.astype(np.float32),atol=1e-7)
        snap=folder/'refresh_snapshots'
        before=torch.load(snap/f'epoch_{epoch:03d}_before.pt',map_location='cpu')
        after=torch.load(snap/f'epoch_{epoch:03d}_after.pt',map_location='cpu')
        assert after['latent_domain']['last_refresh_epoch']==epoch
        for group in ['model','ema','conditional_head']:
            assert all(torch.equal(before[group][key],after[group][key]) for key in before[group])
        assert np.load(snap/f'epoch_{epoch:03d}_source_features.npy',mmap_mode='r').shape==(12742,256)
        assert (snap/f'epoch_{epoch+1:03d}_first_batch_triplets.json').exists()
        del before,after;gc.collect()
    test=read(folder/'testing/completion.json')
    assert test['images']==9433 and test['domains_completed']==7 and not test['smoke_test']
    a=read(folder/'testing/evaluation_config.json');b=read(c01/'testing/evaluation_config.json')
    for key in ['confidence_mode','confidence','nms_iou','score_threshold','input_shape','letterbox','tta','phi','classes','coordinates','domains','strict_load']:
        assert a[key]==b[key],key
    assert a['weights']==str(folder/'best_epoch_weights.pth')
    assert read(ROOT/'features/C07/roi_index.json')==read(__import__('pathlib').Path(ref['C01_study'])/'features/C01/roi_index.json')
    assert read(ROOT/'results/probes/C07/completion.json')['source_only']
    folders={tag:experiments()[tag] for tag in ['T02','M04','C01','C05','C07']}
    means,domains,class_rows=[],[],[]
    source_names={'Japan','India','United_States'}
    for tag,path in folders.items():
        per=list(csv.DictReader((path/'testing/summary.csv').open()));assert len(per)==7
        row=dict(experiment=tag,selected_epoch=read(path/'best_checkpoint.json')['epoch'])
        groups={'all7':per,'source3':[r for r in per if r['domain'] in source_names],
                'target4':[r for r in per if r['domain'] not in source_names]}
        for split,items in groups.items():
            for metric in ['voc_map50','coco_map50','coco_map50_95']:
                row[split+'_'+metric]=float(np.mean([float(r[metric]) for r in items]))
        means.append(row);domains.extend([dict(r,experiment=tag) for r in per])
        for r in per:
            values=read(path/'testing'/r['domain']/'metrics.json')['voc']['per_class']
            class_rows.extend([dict(values[c],experiment=tag,domain=r['domain'],disease=c) for c in CLASSES])
    csv_write(ROOT/'comparison.csv',means);csv_write(ROOT/'per_domain.csv',domains);csv_write(ROOT/'per_class.csv',class_rows)
    rows=[]
    old_root=__import__('pathlib').Path(ref['C01_study'])
    for tag in ['M04','C01','C05','C07']:
        file=(ROOT if tag=='C07' else (__import__('pathlib').Path(ref['direct_control_root']) if tag=='C05' else old_root))/'results/probes'/tag/'summary.csv'
        for r in csv.DictReader(file.open()):
            if r['split']=='test' and r['probe'] in ['feat2_roi_category','feat3_roi_category']:
                rows.append([tag,r['feature_layer'],f"{100*float(r['balanced_accuracy']):.4f}",
                    f"[{100*float(r['balanced_accuracy_ci_low']):.4f},{100*float(r['balanced_accuracy_ci_high']):.4f}]"])
    from selected_head_audit.ensure import ensure
    head_audit=ensure()
    assert head_audit['complete']
    candidate=means[-1]
    parts=['# ROI分支独立GRL进度对照结果','',
        'C07以C05为直接对照，仅将ROI GRL改为按第26轮启用后步数累计；仍用原gamma10曲线，按剩余75轮归一化。ROI头从首轮训练，前25轮detach不变，图像域GRL保持原全局进度。真实类别、ROI头、初始化、权重0.22017749279966878及其余主协议保持。'
        '100轮seed11、最低源验证检测loss选择检测EMA、标准单视图七域9433张及源训练探针均已核验。','',
        table(['实验','所选轮','七域AP50/%','源三域/%','未见四域/%'],
            [[r['experiment'],r['selected_epoch']]+[f"{100*r[k+'_voc_map50']:.6f}" for k in ['all7','source3','target4']] for r in means]),'',
        f"C07相对C05七域差{100*(candidate['all7_voc_map50']-means[-2]['all7_voc_map50']):+.6f}个百分点；"
        f"原单视图七域达到0.41：{candidate['all7_voc_map50']>=.41}。完整逐域逐类及COCO指标保留于CSV。",'',
        table(['实验','层','源类别探针BA/%','图像bootstrap95%区间/%'],rows),'',
        f"所选权重经历ROI特征对抗：{best['epoch']>25}。配对Student/ROI头跟踪复核见selected_head_audit/诊断结果.md。",'',
        '## 解释范围','',
        'C05/C07是当前单seed的ROI GRL时钟消融；判别器学习率、每批更新次数和最终固定权重相同。'
        '所选模型经历刷新轮次为'+str([e for e in range(25,100,10) if e<best['epoch']])+'。'
        '探针使用检测已见过的源训练图像，held-out仅指探针划分。'
        '不能由小幅单seed差异宣称跨seed稳定收益或类别保护的因果机制。未见AP不参与训练方向、权重或checkpoint选择。','']
    (ROOT/'实验结果.md').write_text('\n'.join(parts))
    write(ROOT/'final_verification.json',dict(passed=True,epochs=100,images=9433,domains=7,selected_epoch=best['epoch'],
        selected_ema_matches_paired_state=True,source_probes_complete=True,paired_head_tracking_audit_complete=head_audit['complete'],selected_model_saw_roi_feature_adversary=best['epoch']>25,direct_control='C05',single_change='ROI DANN clock starts at activation; image DANN remains global',
        success=candidate['all7_voc_map50']>=.41))
    print('C07_FINAL_VERIFIED',candidate,flush=True)


if __name__=='__main__':main()
