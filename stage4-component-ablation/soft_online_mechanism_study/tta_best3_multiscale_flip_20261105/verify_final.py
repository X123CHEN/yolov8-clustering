"""Verify complete TTA outputs and recompute all reported baseline comparisons."""
import csv,json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
S=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
def rows(p):return list(csv.DictReader(p.open()))
state=read(S/'status.json');assert state['phase']=='complete' and all(x['phase']=='complete' for x in state['jobs'].values())
assert read(S/'verification.json')['passed']
comparison={(r['experiment'],r['split']):r for r in rows(S/'comparison.csv')};domains={(r['experiment'],r['domain']):r for r in rows(S/'per_domain_comparison.csv')}
assert len(comparison)==9 and len(domains)==21
mapping=read(S/'experiment_paths.json');expected_epochs={'T02_soft_fixed_adv2':29,'T25_hard_online_ema_warm20':29,'T19_soft_online_dynamic_target050':28}
verified={}
for tag,path in mapping.items():
 original=Path(path);p=S/'results'/tag/'testing';done=read(p/'completion.json');cfg=read(p/'evaluation_config.json');oldcfg=read(original/'testing/evaluation_config.json');saved=read(S/'baseline'/f'{tag}.json')
 assert done['images']==9433 and done['domains_completed']==7 and not done['smoke_test']
 assert cfg['gpu']=='0' and cfg['seed']==11 and cfg['strict_load'] and cfg['smoke_limit']==0
 assert cfg['weights']==oldcfg['weights']==str(original/'best_epoch_weights.pth')
 assert saved['best']==read(original/'best_checkpoint.json') and saved['best']['epoch']==expected_epochs[tag]
 for k in ['confidence_mode','confidence','nms_iou','score_threshold','input_shape','letterbox','phi','classes','coordinates','domains']:assert cfg[k]==oldcfg[k],(tag,k)
 assert cfg['tta'] and cfg['tta_scales']==[512,640,768] and cfg['tta_horizontal_flip'] and cfg['tta_views']==6
 assert cfg['tta_merge']=='concatenate normalized decoded candidates then one class-wise NMS'
 new={r['domain']:r for r in rows(p/'summary.csv')};old={r['domain']:r for r in rows(original/'testing/summary.csv')};copied={r['domain']:r for r in rows(S/'baseline'/f'{tag}_summary.csv')}
 assert old==copied and set(new)==set(cfg['domains']) and sum(int(x['images']) for x in new.values())==9433
 for d in cfg['domains']:
  test_ids=Path(cfg['test_lists'][d]).read_text().split();assert len(test_ids)==len(set(test_ids))==int(new[d]['images'])==int(old[d]['images'])
  for sub in ['ground-truth','detection-results']:
   assert {q.stem for q in (p/d/sub).glob('*.txt')}==set(test_ids)
   assert {q.stem for q in (original/'testing'/d/sub).glob('*.txt')}==set(test_ids)
  metric=read(p/d/'metrics.json');assert metric['images']==len(test_ids)
  for k,section,key in [('voc_map50','voc','map50'),('coco_map50','coco','map50'),('coco_map50_95','coco','map50_95')]:
   a,b=float(old[d][k]),float(new[d][k]);r=domains[tag,d]
   assert np.isclose(metric[section][key],b,rtol=0,atol=1e-12)
   assert np.isclose(float(r['baseline_'+k]),a,rtol=0,atol=1e-12) and np.isclose(float(r['tta_'+k]),b,rtol=0,atol=1e-12)
   assert np.isclose(float(r[k+'_delta_pp']),100*(b-a),rtol=0,atol=1e-10)
 for split,ds in [('all7',cfg['domains']),('source3',cfg['domains'][:3]),('target4',cfg['domains'][3:])]:
  r=comparison[tag,split];assert int(r['selected_epoch'])==expected_epochs[tag]
  for k in ['voc_map50','coco_map50','coco_map50_95']:
   a=np.mean([float(old[d][k]) for d in ds]);b=np.mean([float(new[d][k]) for d in ds])
   assert np.isclose(float(r['baseline_'+k]),a,rtol=0,atol=1e-12) and np.isclose(float(r['tta_'+k]),b,rtol=0,atol=1e-12)
   assert np.isclose(float(r[k+'_delta_pp']),100*(b-a),rtol=0,atol=1e-10)
 verified[tag]=dict(passed=True,images=9433,domains=7,gpu=0,selected_epoch=expected_epochs[tag],weight_source='original source-validation-loss-selected detection EMA',tta_views=6,original_protocol_fields_match=True,complete_image_id_sets_match=True,domain_and_aggregate_metrics_recomputed=True,elapsed_s=state['jobs'][tag]['elapsed_s'])
result=dict(passed=True,checked_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),experiments=verified,total_images=3*9433,new_gpu_runs=0)
(S/'final_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False,indent=2))
