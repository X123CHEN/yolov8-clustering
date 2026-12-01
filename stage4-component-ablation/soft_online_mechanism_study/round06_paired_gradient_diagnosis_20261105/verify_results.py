"""Verify paired targets, complete layer measurements, and their persisted summaries."""
import csv,json
from pathlib import Path
import numpy as np
S=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
def entropy(q):
 q=q.astype(np.float64);return -(q*np.log(np.maximum(q,1e-30))).sum(1)
def membership(d,t):
 z=-d/t;z-=z.max(1,keepdims=True);q=np.exp(z);return (q/q.sum(1,keepdims=True)).astype(np.float32)
paths=read(S/'experiment_paths.json');summary={(r['experiment'],r['layer']):r for r in csv.DictReader((S/'summary.csv').open())}
assert read(S/'completion.json')['complete'] and len(summary)==6
checked={};sample_lists=[]
for tag in ['M01','M04']:
 folder=Path(paths[tag]);out=S/'results'/tag;meta=read(out/'completion.json')
 assert meta['complete'] and meta['epoch']==100 and meta['refresh_epoch']==95 and meta['old_target_epoch']==85
 assert meta['seed']==11 and meta['batches']==64 and meta['batch_size']==12 and meta['optimizer_updates']==0 and meta['shared_forward']
 cfg=read(folder/'run_config.json');assert meta['domain_weight']==cfg['adversarial_weight']
 cache=np.load(folder/'domain_cache/epoch_095.npz');old=np.load(folder/'domain_cache/epoch_085.npz');targets=np.load(out/'targets.npz')
 rate=float(cache['target_update_rate']);temperature=.5*float(np.median(np.abs(cache['distances'][:,0]-cache['distances'][:,1])))
 assert meta['target_update_rate']==rate and meta['counter_temperature']==temperature
 for key,t in [('actual',111.03002952565828),('counterfactual',temperature)]:
  fresh=membership(cache['distances'],t);expected=fresh if rate==1. else ((1-rate)*old['soft']+rate*fresh).astype(np.float32)
  assert np.array_equal(targets[key],expected) and np.allclose(expected.sum(1),1,atol=1e-7)
 assert np.array_equal(targets['actual'],cache['soft'])
 a,c=targets['actual'],targets['counterfactual']
 assert np.isclose(entropy(a).mean(),meta['actual_entropy']) and np.isclose(entropy(c).mean(),meta['counter_entropy'])
 assert np.isclose((entropy((a+c)/2)-(entropy(a)+entropy(c))/2).mean(),meta['target_js'])
 samples=read(out/'sampled_images.json');assert len(samples)==768 and len(set(samples))==768
 assert set(samples)<=set(read(folder/'domain_cache/image_index.json'));sample_lists.append(samples)
 rows=list(csv.DictReader((out/'gradients.csv').open()));assert len(rows)==192
 for layer in ['feat1_80x80','feat2_40x40','feat3_20x20']:
  group=[r for r in rows if r['layer']==layer];assert sorted(int(r['batch']) for r in group)==list(range(64))
  for r in group:
   v={k:float(x) for k,x in r.items() if k not in ['experiment','layer']};assert all(np.isfinite(x) for x in v.values())
   d,a,c=[v[k] for k in ['detection_norm','actual_domain_norm','counter_domain_norm']]
   assert d>0 and a>0 and c>0
   assert np.isclose(v['actual_ratio'],a/d) and np.isclose(v['counter_ratio'],c/d)
   expected=np.sqrt(max(a*a+c*c-2*a*c*v['domain_pair_cosine'],0))/a
   assert np.isclose(v['relative_gradient_difference'],expected,rtol=2e-5,atol=2e-5)
   for k in ['actual_detection_cosine','counter_detection_cosine','domain_pair_cosine']:assert abs(v[k])<=1+1e-6
  recorded=summary[tag,layer]
  for k in ['actual_ratio','counter_ratio','actual_detection_cosine','counter_detection_cosine','domain_pair_cosine','relative_gradient_difference']:
   assert np.isclose(float(recorded[k+'_median']),np.median([float(r[k]) for r in group]))
  assert np.isclose(float(recorded['ratio_of_medians']),float(recorded['actual_ratio_median'])/float(recorded['counter_ratio_median']))
 checked[tag]=dict(passed=True,source_images=12742,sampled_images=768,batches=64,layers=3,target_update_rate=rate,fixed_temperature=111.03002952565828,counter_temperature=temperature,targets_exactly_reproduced=True,gradient_norm_cosine_identity=True,summary_recomputed=True)
assert sample_lists[0]==sample_lists[1]
source=(S/'probe.py').read_text();assert source.count('outputs=model(images.cuda())')==1 and source.count('soft_domain_loss(discriminator,outputs[5],q,coefficient)')==1
result=dict(passed=True,experiments=checked,same_source_image_order=True,source_uses_shared_forward=True,gpu_reexecution=False)
(S/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
