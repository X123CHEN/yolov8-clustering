"""Check completed epochs, source-only refreshes, target equations, and evaluation counts."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

suite=Path(__file__).resolve().parent


def main(epoch):
    results=[]
    for path in sorted((suite/'configs').glob('*.json')):
        config=json.loads(path.read_text());folder=suite/config['experiment']
        runtime=json.loads((folder/'run_config.json').read_text())
        with (folder/'metrics/metrics_epoch.csv').open() as stream:
            metrics=list(csv.DictReader(stream))[:epoch]
        assert [int(r['epoch']) for r in metrics]==list(range(1,epoch+1))
        for row in metrics:
            assert all(np.isfinite(float(row[k])) for k in ['train_loss','val_loss','loss_yolo','loss_critic','loss_generator'])
            assert int(row['steps'])==runtime['steps_per_epoch']
        assert runtime['unique_train_images']==12742 and runtime['validation_images']==1592
        assert runtime['online_center_fit']=='soft' and not runtime['smoke_steps']
        assert runtime['temperature_mode']=='fixed' and runtime['triplet_weight']==.3
        assert runtime['alpha_domain']==config['adversarial_weight']
        assert runtime['online_target_update_rate']==.5
        assert runtime['online_center_temperature_ratio']==config['online_center_temperature_ratio']
        audits=[json.loads(x) for x in (folder/'epoch_audit.jsonl').read_text().splitlines()][:epoch]
        assert len(audits)==epoch and all(x['alpha_domain']==config['adversarial_weight'] for x in audits)
        expected=list(range(config['online_warmup_epochs'],epoch,config['online_refresh_interval']))
        assert runtime['warmup_epochs']==config['online_warmup_epochs']
        assert runtime['refresh_interval']==10
        events=[json.loads(x) for x in (folder/'domain_cache/refresh_metrics.jsonl').read_text().splitlines()]
        events=[e for e in events if e['completed_epochs']<epoch]
        assert [e['completed_epochs'] for e in events]==expected
        initial=np.load(folder/'domain_cache/epoch_000.npz')
        previous=initial['soft'];temperature=float(initial['temperature']);errors=[]
        for event in events:
            e=event['completed_epochs']
            assert event['source_images']==12742 and event['next_training_epoch']==e+1
            assert event['online_center_fit']=='soft' and event['temperature']==temperature
            fit=json.loads((folder/f'domain_cache/soft_fit_{e:03d}.json').read_text())
            assert fit['temperature']==temperature*config['online_center_temperature_ratio']
            assert event['center_fit_temperature']==fit['temperature']
            assert np.isfinite(fit['objective']).all() and np.max(np.diff(fit['objective']))<=1e-6
            cache=np.load(folder/f'domain_cache/epoch_{e:03d}.npz')
            logits=-cache['distances']/temperature;logits-=logits.max(1,keepdims=True)
            fresh=np.exp(logits);fresh/=fresh.sum(1,keepdims=True);fresh=fresh.astype(np.float32)
            rate=config['online_target_update_rate']
            target=((1-rate)*previous+rate*fresh).astype(np.float32)
            error=float(np.abs(target-cache['soft']).max());assert error<=2e-7
            errors.append(error);previous=cache['soft']
        best=json.loads((folder/'best_checkpoint.json').read_text())
        if epoch==100:
            done=json.loads((folder/'completion.json').read_text())
            tested=json.loads((folder/'testing/completion.json').read_text())
            assert done['epochs_completed']==100 and not done['smoke_test']
            assert tested['images']==9433 and tested['domains_completed']==7 and not tested['smoke_test']
        results.append(dict(experiment=config['experiment'],epochs=epoch,refresh_epochs=expected,
                            max_target_formula_error=max(errors),best_epoch=best['epoch'],
                            selected_effective_refreshes=sum(e<best['epoch'] for e in expected),
                            val_loss_at_checkpoint=best['val_loss']))
    report=dict(passed=True,epoch=epoch,results=results)
    (suite/'checks'/f'epoch{epoch:03d}_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    lines=[f'# 第{epoch}轮核验','', '四组训练记录、固定温度、刷新日程、软中心目标及软目标混合公式核验通过。','',
           '|实验|完成轮数|有效刷新次数|当前源选best轮|best经历刷新次数|','|---|---:|---:|---:|---:|']
    for r in results:
        lines.append(f"|{r['experiment']}|{epoch}|{len(r['refresh_epochs'])}|{r['best_epoch']}|{r['selected_effective_refreshes']}|")
    (suite/'checks'/f'epoch{epoch:03d}_核验.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--epoch',type=int,choices=[50,100],required=True)
    main(parser.parse_args().epoch)
