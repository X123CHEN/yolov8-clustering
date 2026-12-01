"""Verify M07's complete training, selected EMA and standard seven-domain results."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SUITE=ROOT/'round05_center_target050_100ep_seed11_20261105'
P=SUITE/'M07_student25_r050_fixedT_center050'
read=lambda p:json.loads(p.read_text())
reference=Path(read(P/'experiment_record.json')['reference'])
history=list(csv.DictReader((P/'metrics/metrics_epoch.csv').open()))
audits=[json.loads(l) for l in (P/'epoch_audit.jsonl').read_text().splitlines()]
done=read(P/'completion.json');test=read(P/'testing/completion.json')
assert done['epochs_completed']==100 and not done['smoke_test']
assert test['images']==9433 and test['domains_completed']==7 and not test['smoke_test']
assert [int(x['epoch']) for x in history]==list(range(1,101))
assert [x['epoch'] for x in audits]==list(range(1,101))
best=read(P/'best_checkpoint.json')
assert int(min(history,key=lambda x:float(x['val_loss']))['epoch'])==best['epoch']==28
cfg=read(P/'run_config.json')
assert cfg['resolved_components']==read(SUITE/'configs'/f'{P.name}.json')
assert (cfg['epochs'],cfg['seed'],cfg['total_batch_size'],cfg['smoke_steps'])==(100,11,12,0)
assert cfg['center_update_rate']==.5 and cfg['online_target_update_rate']==.5
assert cfg['online_feature_model']=='student' and cfg['online_student']=='current_non_ema_student'
assert cfg['temperature_mode']=='fixed' and cfg['warmup_epochs']==25 and cfg['refresh_interval']==10
assert cfg['scaler']=='fixed_stage0'
refresh=[json.loads(l) for l in (P/'domain_cache/refresh_metrics.jsonl').read_text().splitlines()]
assert [x['completed_epochs'] for x in refresh]==list(range(25,100,10))
for row in history:
    assert all(np.isfinite(float(row[k])) for k in ['train_loss','val_loss','loss_yolo','loss_generator'])
for row in audits:
    assert row['images_seen']==12742 and row['validation_images']==1592
    assert row['target_temperature']==cfg['temperature'] and row['alpha_domain']==cfg['adversarial_weight']
previous_soft=None
for epoch in [0]+list(range(25,100,10)):
    with np.load(P/f'domain_cache/epoch_{epoch:03d}.npz') as c:
        t=float(c['temperature']);assert t==111.03002952565828
        z=-c['distances']/t;q=np.exp(z-z.max(1,keepdims=True));q=(q/q.sum(1,keepdims=True)).astype(np.float32)
        if previous_soft is not None:q=(.5*previous_soft+.5*q).astype(np.float32)
        assert np.array_equal(q,c['soft']) and np.array_equal(c['hard'],c['distances'].argmin(1))
        previous_soft=c['soft'].copy()
actual=read(P/'testing/evaluation_config.json');assert actual['tta'] is False and actual['strict_load'] and actual['seed']==11
assert actual['weights']==str(P/'best_epoch_weights.pth')
standard=read(SUITE/'run_manifest.json')['historical_evaluation']
keys=['confidence_mode','confidence','nms_iou','score_threshold','input_shape','letterbox','tta','classes','coordinates','test_list_sha256','decoder_sha256']
assert all(actual[k]==standard[k] for k in keys)
metrics={x['domain']:x for x in csv.DictReader((P/'testing/summary.csv').open())}
evaluation=read(SUITE/'run_manifest.json')['evaluation'];values={}
for key,domains in [('all7',evaluation['domains']),('source3',evaluation['source_domains']),('target4',evaluation['target_domains'])]:
    values[key]=float(np.mean([float(metrics[d]['voc_map50']) for d in domains]))
baseline=next(x for x in csv.DictReader((reference.parent/'comparison.csv').open()) if x['experiment']==reference.name)
result=dict(passed=True,experiment=P.name,reference=str(reference),epochs=100,selected_epoch=28,selected_refreshes=[25],
            metrics=values,delta_pp={k:100*(v-float(baseline[k+'_voc_map50'])) for k,v in values.items()},
            standard_evaluation=True,cache_epochs=[0]+list(range(25,100,10)),goal_reached=values['all7']>=.41)
out=SUITE/'checks/M07_final';out.mkdir(parents=True,exist_ok=True)
(out/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
