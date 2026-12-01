import csv, datetime, json, os, subprocess, time
from pathlib import Path
root=Path('/data4/czh/yolov8-cluster/yolov8-hard-clustering')
suite=root/'stage4-component-ablation/soft_online_tuning/round10_hard_online_100ep_seed11_20261101'
old=suite.parent/'round07_feature_stability_100ep_seed11_20261030/T15_soft_online_dynamic_warm25'
def read(p): return json.loads(p.read_text())
def save(p,d): p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
# The only waiting here is bounded startup verification, not training monitoring.
limit=time.monotonic()+360
notification_started=False
while time.monotonic()<limit:
    state=read(suite/'status.json'); jobs=state['jobs']
    if any(j['phase']=='failed' for j in jobs.values()): raise RuntimeError(state)
    if not notification_started and all('worker_pid' in j for j in jobs.values()):
        subprocess.run(['screen','-dmS','round10_milestone_notices','bash',str(suite/'launch_logs/notify_milestones.sh')],check=True)
        notification_started=True
        print('MILESTONE_NOTIFICATIONS_STARTED',flush=True)
    ready=notification_started and all((suite/n/'run_config.json').exists() and (suite/n/'gradient_checks.jsonl').exists() and (suite/n/'gradient_checks.jsonl').stat().st_size>0 for n in jobs)
    if ready: break
    time.sleep(5)
else: raise TimeoutError('Startup observation limit reached. Existing workers remain running; inspect actual artifacts before taking action.')
base=read(old/'run_config.json')
common_keys=['epochs','seed','num_workers','total_batch_size','train_rows','train_appearances','unique_train_images','validation_images','steps_per_epoch','train_txt','val_txt','initial_weights','optimizer','momentum','weight_decay','nominal_lr','fitted_lr','min_lr','scheduler','critic_optimizer','critic_lr','critic_betas','input_shape','phi','fp16','freeze_train','mosaic','mixup','fft','mixstyle','detection_weight','adversarial_weight','triplet_weight','triplet_features','triplet_grouping','best_criterion','smoke_steps','grl_schedule','scheduler_epochs','data_protocol','temperature','temperature_multiplier','temperature_mode','online_feature_model','online_student','online_target_update_rate','scaler','kmeans','deterministic_algorithms','cudnn_benchmark','cudnn_deterministic','cublas_workspace_config','train_order']
common_keys = [k for k in common_keys if k not in ('temperature_mode', 'online_feature_model', 'online_student', 'online_target_update_rate')]
hard_fixed = read(suite.parent/'round02_strength_100ep_seed11_20261025/T05_hard_fixed_adv2/run_config.json')
gpu_rows=list(csv.DictReader(subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,pci.bus_id,name,memory.used,utilization.gpu,driver_version','--format=csv'],text=True).splitlines(),skipinitialspace=True))
gpus={int(r['index']):r for r in gpu_rows}
apps=list(csv.DictReader(subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,process_name,used_memory','--format=csv'],text=True).splitlines(),skipinitialspace=True))
result={}
for n,j in jobs.items():
    cfg=read(suite/'configs'/f'{n}.json'); actual=read(suite/n/'run_config.json')
    assert actual['resolved_components']==cfg,(n,'resolved_components')
    for key in common_keys:
        if key not in ('adversarial_weight', 'online_target_update_rate'):
            assert actual[key]==base[key],(n,key,actual.get(key),base.get(key))
    assert actual['adversarial_weight']==cfg['adversarial_weight']==actual['alpha_domain']
    assert actual['online_target_update_rate']==cfg['online_target_update_rate']
    assert actual['cuda_visible_devices']==str(cfg['gpu'])
    assert actual['warmup_epochs']==cfg['online_warmup_epochs'] and actual['refresh_interval']==cfg['online_refresh_interval']
    assert not actual['smoke_refresh']
    assert not actual['soft_assignment'] and actual['online_clustering']
    assert actual['mode']=='hard' and actual['assignment_mode']=='hard' and actual['center_update']=='online'
    assert actual['domain_loss']=='hard_ce_mean' and actual['temperature_mode']=='fixed'
    assert actual['online_feature_model']==cfg['online_feature_model']
    assert actual['online_student']==('detection_ema_student' if cfg['online_feature_model']=='ema' else 'current_non_ema_student')
    for key in ('epochs','seed','train_txt','val_txt','initial_weights','total_batch_size','steps_per_epoch','fitted_lr','adversarial_weight','triplet_weight','best_criterion','domain_loss'):
        assert actual[key]==hard_fixed[key],(n,key)
    pid=int(j['child_pid'])
    assert any(int(r['pid'])==pid and r['gpu_uuid']==gpus[cfg['gpu']]['uuid'] for r in apps),(n,pid,apps)
    with (suite/n/'gradient_checks.jsonl').open() as f: probe=json.loads(next(f))
    assert probe['epoch']==1 and probe['step']==0 and probe['grl_coeff']==0 and abs(probe['detection']-2.1635172367095947)<1e-7
    result[n]=dict(system_gpu=cfg['gpu'],uuid=gpus[cfg['gpu']]['uuid'],training_pid=pid,worker_pid=j['worker_pid'],warmup_epochs=actual['warmup_epochs'],refresh_interval=actual['refresh_interval'],online_feature_model=actual['online_feature_model'],online_student=actual['online_student'],adversarial_weight=actual['adversarial_weight'],online_target_update_rate=actual['online_target_update_rate'],assignment_mode=actual['assignment_mode'],domain_loss=actual['domain_loss'],first_gradient_probe=probe)
save(suite/'launch_verification.json',dict(verified_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),actual_config_matches_plan=True,gpu_mapping_verified_by_nvidia_smi=True,common_protocol_matches_T15=common_keys,notifications_started=notification_started,experiments=result))
print('ROUND10_ACTUAL_TRAINING_VERIFIED',json.dumps(result,ensure_ascii=False),flush=True)
