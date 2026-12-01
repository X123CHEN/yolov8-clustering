"""Verify first-50-epoch Hard Online execution from configs, audits and caches."""
from pathlib import Path
import csv, datetime, json, subprocess
import numpy as np

suite=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(p.read_text())
rows=lambda p:list(csv.DictReader(p.open()))
lines=lambda p:[json.loads(x) for x in p.read_text().splitlines()]
state=read(suite/'status.json')
reference=suite.parent/'round02_strength_100ep_seed11_20261025/T05_hard_fixed_adv2'
reference_rows=rows(reference/'metrics/metrics_epoch.csv')
gpus={int(r['index']):r['uuid'] for r in csv.DictReader(subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv'],text=True).splitlines(),skipinitialspace=True)}
apps=list(csv.DictReader(subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv'],text=True).splitlines(),skipinitialspace=True))
source=(suite/'source_snapshot/new_experiments/component_ablation/training.py').read_text()
assert "feature_model = ema.ema if components['online_feature_model'] == 'ema' else model" in source
assert 'cache.refresh(feature_model' in source and 'domain_loss = soft_domain_loss if soft else hard_domain_loss' in source
assert read(suite/'verification.json')['hard_targets_ignore_soft_probabilities']
results={}
for name,gpu,feature,warmup in [
 ('T23_hard_online_student_warm20',0,'student',20),
 ('T24_hard_online_student_warm25',1,'student',25),
 ('T25_hard_online_ema_warm20',2,'ema',20),
 ('T26_hard_online_ema_warm25',3,'ema',25)]:
 f=suite/name;cfg=read(suite/'configs'/f'{name}.json');actual=read(f/'run_config.json')
 assert actual['resolved_components']==cfg
 assert actual['epochs']==100 and actual['seed']==11 and actual['cuda_visible_devices']==str(gpu)
 assert not actual['soft_assignment'] and actual['online_clustering'] and actual['domain_loss']=='hard_ce_mean'
 assert actual['mode']==actual['assignment_mode']=='hard' and actual['center_update']=='online'
 assert actual['warmup_epochs']==warmup and actual['refresh_interval']==10
 assert actual['online_feature_model']==feature and actual['online_student']==('detection_ema_student' if feature=='ema' else 'current_non_ema_student')
 assert actual['adversarial_weight']==.029158658325890714 and actual['temperature_mode']=='fixed'
 assert not actual['smoke_refresh'] and actual['smoke_steps']==0
 h=rows(f/'metrics/metrics_epoch.csv');assert len(h)>=50 and [int(r['epoch']) for r in h[:50]]==list(range(1,51))
 for r in h[:50]:
  assert int(r['steps'])==1062 and int(r['images_per_step'])==12
  assert all(np.isfinite(float(r[k])) for k in ['train_loss','val_loss','loss_yolo','loss_triplet','loss_critic'])
 audit=lines(f/'epoch_audit.jsonl')[:50];assert [a['epoch'] for a in audit]==list(range(1,51))
 schedule=list(range(warmup,50,10))
 for a in audit:
  due=[e for e in schedule if e<a['epoch']]
  assert a['last_refresh_epoch']==(due[-1] if due else 0)
  assert a['images_seen']==12742 and a['validation_images']==1592 and a['alpha_domain']==actual['adversarial_weight']
  assert a['assignment_mode']=='hard' and a['center_update']=='online'
 updates=lines(f/'domain_cache/refresh_metrics.jsonl')
 before50=[u for u in updates if u['completed_epochs']<50]
 assert [u['completed_epochs'] for u in before50]==schedule
 with np.load(f/'domain_cache/epoch_000.npz') as init:previous=init['hard'].copy()
 details=[]
 for u in before50:
  e=u['completed_epochs']
  with np.load(f/f'domain_cache/epoch_{e:03d}.npz') as c:
   hard=c['hard'];dist=c['distances']
   assert hard.shape==(12742,) and np.issubdtype(hard.dtype,np.integer) and np.isfinite(dist).all()
   assert np.array_equal(hard,dist.argmin(1)) and np.isin(hard,[0,1]).all()
   change=float(np.mean(hard!=previous));counts=np.bincount(hard,minlength=2).tolist()
   assert abs(change-u['hard_assignment_change_rate'])<1e-12 and counts==u['cluster_sizes'] and min(counts)>0
   assert u['source_images']==12742 and u['temperature_mode']=='fixed'
   previous=hard.copy()
  details.append(dict(completed_epochs=e,first_effective_training_epoch=e+1,hard_change_rate=change,cluster_sizes=counts))
 maxdiff={k:max(abs(float(a[k])-float(b[k])) for a,b in zip(h[:warmup],reference_rows[:warmup])) for k in ['train_loss','val_loss','loss_yolo','loss_triplet','loss_critic']}
 assert max(maxdiff.values())<1e-6,(name,maxdiff)
 job=state['jobs'][name];assert job['phase']=='training'
 for key in ['worker_pid','child_pid']:
  proc=Path('/proc')/str(job[key]);assert proc.exists() and str(suite) in (proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()
 assert any(int(r['pid'])==job['child_pid'] and r['gpu_uuid']==gpus[gpu] for r in apps)
 results[name]=dict(epochs_completed_at_check=len(h),verified_epochs=50,gpu=gpu,gpu_uuid=gpus[gpu],worker_pid=job['worker_pid'],training_pid=job['child_pid'],soft_assignment=False,domain_loss='hard_ce_mean',feature_model=feature,feature_source_evidence='actual run_config plus frozen feature_model selection and cache.refresh call; unchanged verified training source',adversarial_weight=actual['adversarial_weight'],refreshes_affecting_first50=details,refresh_after_epoch50_logged=any(u['completed_epochs']==50 for u in updates),pre_refresh_reference=str(reference),pre_refresh_max_absolute_loss_differences=maxdiff)
screens=subprocess.check_output(['screen','-ls'],text=True);assert 'round10_milestone_notices' in screens
assert read(suite/'epoch050_notification.json')['returncode']==0
result=dict(passed=True,checked_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),scope='first50 actual training, integer targets, refresh schedule, configured feature source and adversarial strength',full_100_epoch_training_preserved=True,completion_notification_screen_alive=True,model_polling=False,experiments=results)
(suite/'diagnostics/epoch050_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
report=['# 第十批50轮诊断','','四组前50轮均完成1062步/轮、12742张源训练图像和1592张源验证图像，损失为有限值；实际GPU和训练进程对应计划，后台完成通知进程存活。','','实际配置与冻结入口确认Soft关闭、hard_ce_mean监督、对抗权重0.029158658325890714。T23/T24使用当前Student，T25/T26使用当前检测EMA；特征来源依据实际run_config及冻结代码中的模型选择和cache.refresh调用核验。','','| 实验 | 已完成轮数 | 特征 | 前50轮实际生效的刷新 | 首次硬标签变化率 | 首次两簇样本数 |','|---|---:|---|---|---:|---|']
for name,r in results.items():
 first=r['refreshes_affecting_first50'][0]
 report.append(f"| {name.split('_')[0]} | {r['epochs_completed_at_check']} | {r['feature_model']} | "+'/'.join(str(u['completed_epochs']) for u in r['refreshes_affecting_first50'])+f" | {first['hard_change_rate']*100:.4f}% | {first['cluster_sizes']} |")
report+=['','20/10组在完成20、30、40轮后刷新，分别从21、31、41轮生效；完成50轮后的刷新用于第51轮，不计入前50轮效果。25/10组在完成25、35、45轮后刷新，分别从26、36、46轮生效。逐轮审计与缓存一致。','', '所有检查范围内的硬标签均为缓存距离的argmin，日志标签变化率与相邻缓存逐图比较一致，两簇均非空。缓存附带软概率和固定温度不参与Hard训练目标。首次刷新前的各项损失与同权重T05 Hard Fixed一致（逐项误差见JSON），四组的分歧发生在计划中的在线更新之后。','', '此记录核验执行过程，不依据中途AP评价最终方案。保留完整100轮与源验证loss选权，完成后统一七域评估并报告单组件及交互结果；后续优先级以../../后续实验安排.md及会话最新约定为准，等待期间不进行模型轮询。','']
(suite/'diagnostics/epoch050_comparison.md').write_text('\n'.join(report))
print(json.dumps({n:{k:r[k] for k in ['epochs_completed_at_check','feature_model','refreshes_affecting_first50','refresh_after_epoch50_logged']} for n,r in results.items()},ensure_ascii=False))
