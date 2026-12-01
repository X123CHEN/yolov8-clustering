"""Compare recorded recipes, archived source, trajectories, metrics, and timing."""
import csv
import json
from pathlib import Path
from statistics import mean,median

ROOT=Path('/data4/czh/yolov8-cluster/yolov8-hard-clustering')
S2=ROOT/'stage2-k-way/kway_comparison_100ep_seed11_20261015'
S3=ROOT/'stage3-soft-online/soft_online_100ep_seed11_20261016_175055'
HERE=Path(__file__).resolve().parent
RUNS={'Stage2':S2/'04_latent_kway_unique','A':S3/'A_hard_fixed','B':S3/'B_soft_fixed','C':S3/'C_hard_online','D':S3/'D_soft_online'}


def load(path):return json.loads(path.read_text())
def csv_rows(path):
    with path.open() as stream:return list(csv.DictReader(stream))
def write_csv(name,rows):
    with (HERE/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def write_json(name,value):(HERE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def diffs(a,b):return {key:dict(stage2=a.get(key),stage3_A=b.get(key)) for key in sorted(a.keys()|b.keys()) if a.get(key)!=b.get(key)}


old=load(RUNS['Stage2']/'run_config.json');new=load(RUNS['A']/'run_config.json')
write_json('training_config_differences.json',diffs(old,new))
ignored={'experiment','cuda_visible_devices','train_txt','val_txt','label_audit'}
common={key:dict(stage2=old[key],stage3_A=new.get(key),equal=old[key]==new.get(key)) for key in old if key not in ignored}
old_audit=dict(old['label_audit']);new_audit=dict(new['label_audit'])
old_audit.pop('artifact');new_audit.pop('artifact')
common['label_audit_without_path']=dict(stage2=old_audit,stage3_A=new_audit,equal=old_audit==new_audit)
write_json('shared_training_fields.json',common)
old_eval=load(RUNS['Stage2']/'testing/evaluation_config.json');new_eval=load(RUNS['A']/'testing/evaluation_config.json')
write_json('evaluation_config_differences.json',diffs(old_eval,new_eval))
ignore_eval={'experiment','gpu','weights','weights_sha256','decoder_path'}
eval_protocol={key:dict(stage2=old_eval[key],stage3_A=new_eval.get(key),equal=old_eval[key]==new_eval.get(key)) for key in old_eval if key not in ignore_eval}
write_json('shared_evaluation_fields.json',eval_protocol)
changed,missing,identical=[],[],[]
for old_path in (S2/'source_snapshot').rglob('*'):
    if not old_path.is_file() or '__pycache__' in old_path.parts or old_path.suffix=='.pyc':continue
    relative=old_path.relative_to(S2/'source_snapshot')
    new_path=S3/'source_snapshot'/relative
    if not new_path.exists():missing.append(str(relative))
    elif old_path.read_bytes()!=new_path.read_bytes():changed.append(str(relative))
    else:identical.append(str(relative))
write_json('historical_source_comparison.json',dict(identical_files=identical,changed=changed,missing=missing))
trajectories={};time_rows=[];trajectory_rows=[];result_rows=[]
for label,folder in RUNS.items():
    rows=csv_rows(folder/'metrics/metrics_epoch.csv');trajectories[label]=rows
    checkpoints=load(folder/'best_checkpoint.json')
    audits=[json.loads(line) for line in (folder/'epoch_audit.jsonl').read_text().splitlines()]
    timing=load(folder/'timing.json')
    batch_s=sum(float(r['train_time_s']) for r in rows)
    val_s=sum(float(r['val_time_s']) for r in rows)
    epoch_s=sum(float(r['epoch_time_s']) for r in rows)
    residual=epoch_s-batch_s-val_s
    time_rows.append(dict(experiment=label,epochs=len(rows),steps=sum(int(r['steps']) for r in rows),
                          all_epochs_full_images=all(r['images_seen']==12742 for r in audits),
                          training_wall_s=timing['training_s'],batch_s=batch_s,val_loss_s=val_s,
                          other_in_epoch_s=residual,wall_minus_epoch_sum_s=timing['training_s']-epoch_s,
                          mean_train_step_s=batch_s/sum(int(r['steps']) for r in rows),
                          min_epoch_batch_s=min(float(r['train_time_s']) for r in rows),
                          median_epoch_batch_s=median(float(r['train_time_s']) for r in rows),
                          max_epoch_batch_s=max(float(r['train_time_s']) for r in rows)))
    for row,audit in zip(rows,audits):
        trajectory_rows.append(dict(experiment=label,**{key:row[key] for key in ('epoch','train_loss','val_loss','map_50','train_time_s','val_time_s','epoch_time_s')},
                                    images_seen=audit['images_seen'],grl=audit['grl_coeff']))
    test=csv_rows(folder/'testing/summary.csv')
    voc=sum(float(r['voc_map50']) for r in test)/7
    test_lookup={r['domain']:r for r in test}
    source=['Japan','India','United_States']
    target=['Norway','new_Czech','new_China_Drone','new_China_MotorBike']
    completion=load(folder/'completion.json');eval_completion=load(folder/'testing/completion.json')
    assert len(rows)==100 and sum(int(r['steps']) for r in rows)==106200
    assert completion['epochs_completed']==100 and not completion['smoke_test']
    assert eval_completion['images']==9433 and eval_completion['domains_completed']==7
    assert checkpoints['epoch']==int(min(rows,key=lambda r:float(r['val_loss']))['epoch'])
    result_rows.append(dict(experiment=label,selected_epoch=checkpoints['epoch'],best_val_loss=checkpoints['val_loss'],
                            voc_avg7_percent=voc*100,
                            voc_source3_percent=mean(float(test_lookup[d]['voc_map50']) for d in source)*100,
                            voc_target4_percent=mean(float(test_lookup[d]['voc_map50']) for d in target)*100,
                            train_hours=timing['training_s']/3600))
write_csv('timing_breakdown.csv',time_rows);write_csv('epoch_trajectory.csv',trajectory_rows);write_csv('result_comparison.csv',result_rows)
warmup=[]
for a,b in [('Stage2','A'),('A','C'),('B','D')]:
    for i in range(10):
        left,right=trajectories[a][i],trajectories[b][i]
        warmup.append(dict(pair=f'{a}/{b}',epoch=i+1,
                           left_train_loss=left['train_loss'],right_train_loss=right['train_loss'],
                           train_loss_difference=float(right['train_loss'])-float(left['train_loss']),
                           left_val_loss=left['val_loss'],right_val_loss=right['val_loss'],
                           val_loss_difference=float(right['val_loss'])-float(left['val_loss'])))
write_csv('warmup_comparison.csv',warmup)
old_test={r['domain']:r for r in csv_rows(RUNS['Stage2']/'testing/summary.csv')}
new_test={r['domain']:r for r in csv_rows(RUNS['A']/'testing/summary.csv')}
write_csv('seven_domain_delta.csv',[dict(domain=d,stage2_voc_percent=100*float(old_test[d]['voc_map50']),
    A_voc_percent=100*float(new_test[d]['voc_map50']),
    difference_pp=100*(float(new_test[d]['voc_map50'])-float(old_test[d]['voc_map50']))) for d in old_test])
a,b=result_rows[:2]
t0,t1=time_rows[:2]
evidence=dict(shared_training_fields_equal=all(v['equal'] for v in common.values()),
              shared_evaluation_fields_equal=all(v['equal'] for v in eval_protocol.values()),
              legacy_source_identical=not changed and not missing,
              legacy_source_file_count=len(identical),
              all_runs_complete_and_checkpoint_selection_matches_minimum=True,
              stage2_to_A_voc_delta_pp=b['voc_avg7_percent']-a['voc_avg7_percent'],
              stage2_to_A_train_wall_increase_percent=100*(b['train_hours']/a['train_hours']-1),
              stage2_to_A_step_time_increase_percent=100*(t1['mean_train_step_s']/t0['mean_train_step_s']-1),
              extra_wall_s=t1['training_wall_s']-t0['training_wall_s'],
              extra_batch_s=t1['batch_s']-t0['batch_s'],
              results=result_rows,timing=time_rows)
write_json('static_evidence.json',evidence)
print(json.dumps(evidence,ensure_ascii=False,indent=2))
