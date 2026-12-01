"""Verify the fixed candidate and report all metrics without selecting test AP."""
import csv
import gc

import numpy as np
import torch

from common import ROOT, CLASSES, experiments, read, write, csv_write
from report_semantics import table
from condition_usage_audit.run_selected import ensure_selected_audit
from fab_batch_audit.compare_records import summarize_run as summarize_fab_batches


def main():
    suite=ROOT/'model_validation';folder=suite/'C01_online_class_conditional'
    config=read(folder/'run_config.json');done=read(folder/'completion.json')
    assert done['epochs_completed']==100 and not done['smoke_test']
    assert config['seed']==11 and config['total_batch_size']==12 and config['input_shape']==[640,640]
    assert config['unique_train_images']==12742 and config['validation_images']==1592
    assert config['conditional_adversarial_weight']==read(suite/'weight_calibration.json')['conditional_weight']
    reference=read(experiments()['M04']/'run_config.json')
    for key in ['initial_weights','detection_weight','adversarial_weight','triplet_weight','triplet_enabled',
                'warmup_epochs','refresh_interval','temperature_mode','temperature_multiplier','temperature',
                'online_target_update_rate','online_feature_model','best_criterion','critic_lr','critic_betas',
                'fitted_lr','min_lr','optimizer','scheduler','data_protocol','fp16','mosaic','mixup']:
        assert config[key]==reference[key],key
    metrics=list(csv.DictReader((folder/'metrics/metrics_epoch.csv').open()))
    best=read(folder/'best_checkpoint.json')
    assert len(metrics)==100 and [int(r['epoch']) for r in metrics]==list(range(1,101))
    selected=min(metrics,key=lambda r:float(r['val_loss']))
    assert int(selected['epoch'])==best['epoch'] and float(selected['val_loss'])==best['val_loss']
    selected_state=torch.load(folder/'best_training_state.pt',map_location='cpu')
    assert selected_state['epoch']==best['epoch'] and selected_state['best_val_loss']==best['val_loss']
    del selected_state;gc.collect()
    assert read(ROOT/'features/C01/roi_index.json')==read(ROOT/'features/T02/roi_index.json')
    with np.load(folder/'domain_cache/epoch_000.npz') as initial, np.load(experiments()['M04']/'domain_cache/epoch_000.npz') as old:
        for key in ['centers','hard','soft','distances']:assert np.array_equal(initial[key],old[key]),key
    snapshots=[]
    for epoch in range(25,100,10):
        cache=folder/'domain_cache'/f'epoch_{epoch:03d}.npz'
        with np.load(cache) as a:
            assert float(a['temperature'])==config['temperature']
            d=a['distances'];z=-d/config['temperature'];fresh=np.exp(z-z.max(1,keepdims=True));fresh/=fresh.sum(1,keepdims=True)
            assert np.allclose(a['soft'],fresh.astype(np.float32),atol=1e-7)
            assert np.array_equal(a['hard'],d.argmin(1))
        snap=folder/'refresh_snapshots'
        before=torch.load(snap/f'epoch_{epoch:03d}_before.pt',map_location='cpu')
        after=torch.load(snap/f'epoch_{epoch:03d}_after.pt',map_location='cpu')
        assert before['epoch']==after['epoch']==epoch
        assert before['source_validation_loss']==after['source_validation_loss']==float(metrics[epoch-1]['val_loss'])
        for group in ['model','ema','conditional_head']:
            assert before[group].keys()==after[group].keys()
            assert all(torch.equal(before[group][k],after[group][k]) for k in before[group]),(epoch,group)
        assert after['latent_domain']['last_refresh_epoch']==epoch
        assert np.load(snap/f'epoch_{epoch:03d}_source_features.npy',mmap_mode='r').shape==(12742,256)
        assert (snap/f'epoch_{epoch+1:03d}_first_batch_triplets.json').exists()
        snapshots.append(dict(epoch=epoch,before=str(snap/f'epoch_{epoch:03d}_before.pt'),after=str(snap/f'epoch_{epoch:03d}_after.pt')))
        del before,after;gc.collect()
    test=read(folder/'testing/completion.json')
    assert test['images']==9433 and test['domains_completed']==7 and not test['smoke_test']
    evalcfg=read(folder/'testing/evaluation_config.json');evalref=read(experiments()['M04']/'testing/evaluation_config.json')
    for key in ['confidence_mode','confidence','nms_iou','score_threshold','input_shape','letterbox','tta','phi','classes','coordinates','domains','strict_load']:
        assert evalcfg[key]==evalref[key],key
    assert evalcfg['weights']==str(folder/'best_epoch_weights.pth')
    condition_audit=ensure_selected_audit()
    summarize_fab_batches(folder,ROOT/'fab_batch_audit/C01_complete')
    folders={k:experiments()[k] for k in ['T02','M04']};folders['C01']=folder
    sources=['India','Japan','United_States'];rows=[];domains=[];class_rows=[];class_means=[]
    for tag,path in folders.items():
        per=list(csv.DictReader((path/'testing/summary.csv').open()))
        assert len(per)==7
        source=[r for r in per if r['domain'] in sources];target=[r for r in per if r['domain'] not in sources]
        assert len(source)==3 and len(target)==4
        row=dict(experiment=tag,selected_epoch=read(path/'best_checkpoint.json')['epoch'])
        for split,items in [('all7',per),('source3',source),('target4',target)]:
            for name in ['voc_map50','coco_map50','coco_map50_95']:
                row[f'{split}_{name}']=float(np.mean([float(r[name]) for r in items]))
        rows.append(row)
        domains.extend([dict(r,experiment=tag) for r in per])
        for domain in per:
            values=read(path/'testing'/domain['domain']/'metrics.json')['voc']['per_class']
            class_rows.extend([dict(experiment=tag,domain=domain['domain'],disease=c,**values[c]) for c in CLASSES])
        for split,items in [('all7',per),('source3',source),('target4',target)]:
            names={r['domain'] for r in items}
            for c in CLASSES:
                class_means.append(dict(experiment=tag,split=split,disease=c,
                    voc_ap50=float(np.mean([float(r['ap50']) for r in class_rows if r['experiment']==tag and r['disease']==c and r['domain'] in names]))))
    csv_write(ROOT/'final_comparison.csv',rows);csv_write(ROOT/'final_per_domain.csv',domains)
    csv_write(ROOT/'final_per_class.csv',class_rows);csv_write(ROOT/'final_class_means.csv',class_means)
    candidate=rows[-1];baseline=rows[1]
    parts=['# 唯一类别条件机制验证结果','',
        '100轮seed11、最低源验证检测loss选检测EMA、标准单视图七域9433张均已核验。'
        '本次只增加共享类别条件ROI域对抗，FAB、原图像域对抗和M04刷新配置保持。','',
        table(['模型','所选轮','七域VOC AP50/%','源三域/%','未见四域/%'],
            [[r['experiment'],r['selected_epoch']]+[f"{100*r[k+'_voc_map50']:.6f}" for k in ['all7','source3','target4']] for r in rows]),'',
        f"C01相对直接对照M04七域差为{100*(candidate['all7_voc_map50']-baseline['all7_voc_map50']):+.6f}个百分点。"
        f"七域原始值≥0.41：{candidate['all7_voc_map50']>=.41}。源域与未见域取舍、COCO指标和逐域结果全部保留于CSV。",'',
        '## 类别检测取舍','',
        table(['集合','类别','M04 AP50/%','C01 AP50/%','差/百分点'],
            [[r['split'],r['disease'],f"{100*next(x['voc_ap50'] for x in class_means if x['experiment']=='M04' and x['split']==r['split'] and x['disease']==r['disease']):.4f}",
              f"{100*r['voc_ap50']:.4f}",f"{100*(r['voc_ap50']-next(x['voc_ap50'] for x in class_means if x['experiment']=='M04' and x['split']==r['split'] and x['disease']==r['disease'])):+.4f}"]
             for r in class_means if r['experiment']=='C01']),'',
        '## 同协议类别探针','']
    probe_rows=[]
    for tag in ['T02','M04','C01']:
        assert read(ROOT/'results/probes'/tag/'completion.json')['source_only']
        for r in csv.DictReader((ROOT/'results/probes'/tag/'summary.csv').open()):
            if r['split']=='test' and r['probe'].endswith('_roi_category'):
                probe_rows.append([tag,r['feature_layer'],f"{float(r['macro_f1']):.4f}",f"{float(r['balanced_accuracy']):.4f}",
                    f"[{float(r['balanced_accuracy_ci_low']):.4f}, {float(r['balanced_accuracy_ci_high']):.4f}]"])
    parts += [table(['模型','层','macro-F1','BA','BA 95%区间'],probe_rows),'',
        '## 类别条件输入配对诊断','',
        '[源训练配对诊断报告](condition_usage_audit/selected_best/诊断结果.md)已生成；'
        '使用正式所选轮次的配对Student与条件判别器，同前向改变类别输入，记录输出和梯度。'
        '该即时敏感性不代替匹配训练对照，不用于改权重或重新选checkpoint。','',
        '## FAB刷新后batch记录','',
        '[同前向batch-hard记录对照](fab_batch_audit/C01_complete/诊断结果.md)覆盖八次刷新后的首个batch。'
        '逐层、逐池、逐类报告初始分组与假设在线分组下的索引及域关系变化；'
        '这些记录不包含hinge激活或FAB/域对抗的配对梯度，不能据此证明冲突。','',
        '## 解释边界','',
        '所选模型经历的刷新为'+str([e for e in range(25,100,10) if e<best['epoch']])+'。'
        '额外快照和源探针只用于机制分析；未见域没有参与选权、损失权重或方向决策。'
        '本次是单seed检验，新增实例级条件约束同时增加一个训练判别器及辅助损失，不能据此证明唯一因果根因或跨seed稳定收益。'
        '不据本次七域结果继续调权重、增加候选或替换正式checkpoint。','']
    (ROOT/'final_results.md').write_text('\n'.join(parts))
    write(suite/'final_verification.json',dict(passed=True,epochs=100,seed=11,images=9433,domains=7,
        selected_epoch=best['epoch'],initial_targets_match_M04=True,refresh_snapshots=snapshots,
        standard_protocol=True,source_probes_complete=True,condition_usage_audit_complete=True,fab_batch_audit_complete=True,
        condition_usage_checkpoint_epoch=condition_audit['checkpoint_epoch'],comparison=str(ROOT/'final_comparison.csv')))
    print('FINAL_VERIFIED',candidate,flush=True)


if __name__=='__main__':main()
