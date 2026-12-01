"""Verify alignment exposure, optimizer steps and unchanged J02 refresh equations."""
import csv
import json
from pathlib import Path
import numpy as np
suite=Path(__file__).resolve().parent

def read(p): return json.loads(p.read_text())
def lines(p): return [json.loads(s) for s in p.read_text().splitlines()]

def main(epoch):
    m=read(suite/'run_manifest.json'); folder=suite/m['experiment']; c=read(folder/'run_config.json')
    with (folder/'metrics/metrics_epoch.csv').open() as f: metrics=list(csv.DictReader(f))[:epoch]
    audits=lines(folder/'epoch_audit.jsonl')[:epoch]
    assert len(audits)==epoch and [int(r['epoch']) for r in metrics]==list(range(1,epoch+1))
    assert c['align_type']=='supcon' and c['supcon_temp']==.07 and c['alignment_weight']==.3
    assert not c['triplet_enabled'] and c['triplet_weight']==0
    assert c['steps_per_epoch']==1062 and c['unique_train_images']==12742 and c['validation_images']==1592
    assert c['online_center_fit']=='soft' and c['online_feature_model']=='student'
    assert c['online_target_update_rate']==.5 and c['temperature_mode']=='fixed'
    for row,a in zip(metrics,audits):
        assert int(row['steps'])==1062 and a['discriminator_updates']==[1062]
        assert a['images_seen']==12742 and a['validation_images']==1592
        assert a['align_type']=='supcon' and not a['triplet_enabled'] and a['valid_triplet_anchors']==0
        assert a['valid_alignment_anchors']>0 and a['loss_supcon']>0 and a['loss_supcon']==a['loss_alignment']
        assert all(np.isfinite(float(row[k])) for k in ('train_loss','val_loss','loss_yolo','loss_generator','loss_critic'))
        expected=float(row['loss_yolo'])+c['adversarial_weight']*float(row['loss_generator'])+.3*a['loss_supcon']
        assert abs(float(row['train_loss'])-expected)<1e-5
        assert float(row['loss_triplet'])==0
    events=[e for e in lines(folder/'domain_cache/refresh_metrics.jsonl') if e['completed_epochs']<epoch]
    expected_epochs=list(range(25,epoch,10))
    assert [e['completed_epochs'] for e in events]==expected_epochs
    initial=np.load(folder/'domain_cache/epoch_000.npz');previous=initial['soft'];T=float(initial['temperature']);errors=[]
    assert T==c['temperature'] and abs(T-111.03002952565828)<1e-8
    for event in events:
        e=event['completed_epochs']
        assert event['source_images']==12742 and event['temperature']==T and event['online_center_fit']=='soft'
        fit=read(folder/f'domain_cache/soft_fit_{e:03d}.json')
        assert np.isfinite(fit['objective']).all() and np.max(np.diff(fit['objective']))<=1e-6
        cache=np.load(folder/f'domain_cache/epoch_{e:03d}.npz')
        logit=-cache['distances']/T;logit-=logit.max(1,keepdims=True)
        fresh=np.exp(logit);fresh/=fresh.sum(1,keepdims=True)
        target=(.5*previous+.5*fresh.astype(np.float32)).astype(np.float32)
        error=float(np.abs(target-cache['soft']).max());assert error<=2e-7
        previous=cache['soft'];errors.append(error)
    if epoch==100:
        import torch
        state=torch.load(folder/'training_state.pt',map_location='cpu')
        assert state['epoch']==100 and state['global_step']==106200 and state['ema_updates']==106200
        steps={int(s['step']) for opt in state['critic_optimizers'] for s in opt['state'].values()}
        assert steps=={106200}
    best=read(folder/'best_checkpoint.json')
    report=dict(passed=True,epoch=epoch,student_steps=1062*epoch,critic_steps=1062*epoch,align_type='supcon',
      loss_supcon=audits[-1]['loss_supcon'],refresh_epochs=expected_epochs,temperature=T,target_rate=.5,
      max_target_equation_error=max(errors),selected_epoch=best['epoch'],selected_online_epochs=max(0,best['epoch']-25))
    (suite/'checks'/f'epoch{epoch:03d}_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (suite/'checks'/f'epoch{epoch:03d}_记录.md').write_text(f'''# S01 第{epoch}轮记录

训练损失有限，SupCon生效、FAB关闭；Student及域判别器各完成{1062*epoch}步。
软中心目标函数、固定T0={T}及r=0.5目标混合核验通过，刷新轮数为{expected_epochs}。
当前源验证最低loss选权：第{best['epoch']}轮，已使用在线目标{max(0,best['epoch']-25)}轮。
''')
    return report

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--epoch',type=int,choices=[50,100],required=True)
    print(json.dumps(main(p.parse_args().epoch),ensure_ascii=False))
