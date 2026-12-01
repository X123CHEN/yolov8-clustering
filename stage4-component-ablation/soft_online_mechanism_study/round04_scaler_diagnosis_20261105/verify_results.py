"""Verify persisted scaler diagnostics against their saved source features and targets."""
import csv,json
from pathlib import Path
import numpy as np
S=Path(__file__).resolve().parent
metrics={(x['experiment'],x['checkpoint'],x['scaler']):x for x in csv.DictReader((S/'results/scaler_metrics.csv').open())}
pairs={(x['experiment'],x['checkpoint']):x for x in csv.DictReader((S/'results/scaler_pairs.csv').open())}
assert len(metrics)==8 and len(pairs)==4
entropy=lambda q:-(q*np.log(np.maximum(q,1e-30))).sum(1)
for tag,epoch in [('M01',27),('M04',31)]:
 p=S/'results/features'/tag;paths=json.loads((p/'image_index.json').read_text());assert len(paths)==12742
 for ck,e in [('best_ema',epoch),('last_ema',100)]:
  meta=json.loads((p/f'{ck}_metadata.json').read_text());assert meta['epoch']==e and meta['samples']==12742 and meta['weights']=='detection_ema'
  raw=np.load(p/f'{ck}_feat1.npy').astype(np.float64);assert raw.shape==(12742,256) and np.isfinite(raw).all()
  out=S/'results/scaler_comparison'/tag/ck;sc=np.load(out/'scalers.npz');assignments=[]
  for arm,prefix in [('s0','s0'),('source_refit','current')]:
   z=(raw-sc[prefix+'_mean'])/sc[prefix+'_scale'];cache=np.load(out/f'{arm}.npz')
   d=np.stack([np.square(z-c).sum(1) for c in cache['centers']],1);assert np.allclose(d,cache['distances'],rtol=1e-10,atol=1e-10)
   logits=-d/111.03002952565828;logits-=logits.max(1,keepdims=True);q=np.exp(logits);q/=q.sum(1,keepdims=True)
   assert np.allclose(q,cache['soft'],atol=1e-12) and np.array_equal(cache['labels'],d.argmin(1))
   row=metrics[tag,ck,arm];assert np.isclose(entropy(q).mean(),float(row['entropy']))
   assignments.append((cache['labels'],q))
  (a,qa),(b,qb)=assignments
  if np.mean(a!=b)>.5:b=1-b;qb=qb[:,::-1]
  row=pairs[tag,ck];assert np.isclose(np.mean(a!=b),float(row['aligned_hard_change']))
  assert np.isclose((entropy((qa+qb)/2)-(entropy(qa)+entropy(qb))/2).mean(),float(row['target_js']))
(S/'verification.json').write_text(json.dumps(dict(passed=True,source_images=12742,checkpoints=4,arms=8,feature_sources_correct=True,distance_target_and_pair_metrics_recomputed=True,new_gpu_extraction=False),indent=2)+'\n')
print('Scaler diagnostics verified')
