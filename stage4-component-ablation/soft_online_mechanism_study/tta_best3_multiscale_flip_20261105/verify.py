"""Verify normalized flip inversion, one-view equivalence and six-view inference."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
S=Path(__file__).resolve().parent;sys.path.insert(0,str(S/'source_snapshot'))
from new_experiments.component_ablation.bootstrap import setup
setup(S/'source_snapshot')
from new_experiments.component_ablation.tta_inference import TTAStandardYOLO,undo_horizontal_flip
from new_experiments.component_ablation.evaluation import StandardConfidenceYOLO,verify_standard_confidence
from new_experiments.component_ablation.standard_utils_bbox import DecodeBox
from utils.comparison_evaluation import ROOT,DOMAINS
from utils.utils import seed_everything
assert torch.cuda.is_available() and torch.cuda.device_count()==1
seed_everything(11);torch.set_num_threads(2);verify_standard_confidence()
# A continuous normalized box x=[.1,.3] becomes [.7,.9] after a horizontal flip.
x=torch.tensor([[[.2,.4,.2,.3,.9,.1,.2,.3]]]);inv=undo_horizontal_flip(x)
assert torch.allclose(inv[0,0,:4],torch.tensor([.8,.4,.2,.3])) and torch.allclose(undo_horizontal_flip(inv),x)
# Two views of the same box must merge once, while a separate class remains separate.
pred=torch.tensor([[[.2,.4,.2,.3,.9,.1,.2,.3],[.2,.4,.2,.3,.8,.1,.2,.3],[.2,.4,.2,.3,.1,.95,.2,.3]]])
result=DecodeBox(4,[640,640]).non_max_suppression(pred,4,[640,640],[300,1000],False,conf_thres=.001,nms_thres=.5)[0]
assert len(result)==2 and set(result[:,-1])=={0.,1.}
assert np.allclose(result[0,:4],[75,100,165,300],atol=1e-4)
records=[]
for tag,path in json.loads((S/'experiment_paths.json').read_text()).items():
 p=Path(path);baseline=json.loads((S/'baseline'/f'{tag}.json').read_text());assert baseline['best']['epoch'] in [28,29]
 model=TTAStandardYOLO(model_path=str(p/'best_epoch_weights.pth'),classes_path=str(ROOT/'model_data/rdd_classes.txt'),phi='s',input_shape=[640,640],confidence=.001,nms_iou=.5,letterbox_image=False,cuda=True)
 max_difference=0.;saved_max_difference=0.
 for domain in DOMAINS:
  base=ROOT/'datasets/RDD2022'/domain;image_id=(base/'ImageSets/Main/test_all.txt').read_text().split()[0]
  with Image.open(base/'JPEGImages'/f'{image_id}.jpg') as im:
   normal=StandardConfidenceYOLO.predict(model,im);single=model.predict_views(im,[(640,False)]);aug=model.predict(im)
  assert len(normal)==len(single)
  for a,b in zip(normal,single):
   assert a['category']==b['category'];diff=max(abs(a['score']-b['score']),max(abs(x-y) for x,y in zip(a['bbox'],b['bbox'])));max_difference=max(max_difference,diff)
  assert max_difference<=1e-6
  saved=[]
  for line in (p/'testing'/domain/'detection-results'/f'{image_id}.txt').read_text().splitlines():
   cls,score,*box=line.split();saved.append(dict(category=model.class_names.index(cls),score=float(score),bbox=list(map(float,box))))
  assert len(saved)==len(single),(tag,domain,len(saved),len(single))
  for a,b in zip(saved,single):
   assert a['category']==b['category'];diff=max(abs(a['score']-b['score']),max(abs(x-y) for x,y in zip(a['bbox'],b['bbox'])));saved_max_difference=max(saved_max_difference,diff)
  assert saved_max_difference<=.01,(tag,domain,saved_max_difference)
  assert all(np.isfinite([d['score']]+d['bbox']).all() for d in aug)
  records.append(dict(experiment=tag,domain=domain,image=image_id,single_detections=len(single),tta_detections=len(aug)))
 print('VERIFIED',tag,'one_view_max_error',max_difference,'historical_max_error',saved_max_difference,flush=True)
 del model;torch.cuda.empty_cache()
(S/'verification.json').write_text(json.dumps(dict(passed=True,flip_inverse=True,mixed_view_classwise_nms=True,single_view_equivalence=True,historical_predictions_match_atol=.01,models=3,domains_each=7,checks=records),ensure_ascii=False,indent=2)+'\n')
print('ALL_TTA_CHECKS_PASSED',flush=True)
