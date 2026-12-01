"""Check J02 single-view reproduction and the inherited six-view TTA pipeline."""
import os
import sys
from pathlib import Path
from common import SUITE,gpu_environment,read,write

os.environ.update(gpu_environment(4))
sys.path.insert(0,str(SUITE/'source_snapshot'))

import numpy as np
import torch
from PIL import Image
from new_experiments.component_ablation.bootstrap import setup
setup(SUITE/'source_snapshot')
from new_experiments.component_ablation.evaluation import StandardConfidenceYOLO,verify_standard_confidence
from new_experiments.component_ablation.tta_inference import TTAStandardYOLO,undo_horizontal_flip
from new_experiments.component_ablation.standard_utils_bbox import DecodeBox
from utils.utils import seed_everything

manifest = read(SUITE/'run_manifest.json')
baseline = read(SUITE/'baseline/evaluation_config.json')
original = Path(manifest['source_dependency_reference'])
for relative in ['nets/yolo.py','nets/backbone.py','utils/utils.py','utils/comparison_evaluation.py',
                 'new_experiments/component_ablation/standard_utils_bbox.py']:
    assert (original/relative).read_bytes() == (SUITE/'source_snapshot'/relative).read_bytes(),relative
assert read(SUITE/'baseline/best_checkpoint.json')['epoch'] == 30
assert read(Path(manifest['run'])/'best_checkpoint.json') == read(SUITE/'baseline/best_checkpoint.json')
assert manifest['weights'] == baseline['weights']
assert torch.cuda.is_available() and torch.cuda.device_count()==1
torch.set_num_threads(2);seed_everything(11);verify_standard_confidence()
x = torch.tensor([[[.2,.4,.2,.3,.9,.1,.2,.3]]])
assert torch.allclose(undo_horizontal_flip(x)[0,0,:4],torch.tensor([.8,.4,.2,.3]))
assert torch.allclose(undo_horizontal_flip(undo_horizontal_flip(x)),x)
prediction = torch.tensor([[[.2,.4,.2,.3,.9,.1,.2,.3],
                             [.2,.4,.2,.3,.8,.1,.2,.3],
                             [.2,.4,.2,.3,.1,.95,.2,.3]]])
result = DecodeBox(4,[640,640]).non_max_suppression(prediction,4,[640,640],[300,1000],False,
                                                 conf_thres=.001,nms_thres=.5)[0]
assert len(result)==2 and set(result[:,-1])=={0.,1.}
assert np.allclose(result[0,:4],[75,100,165,300],atol=1e-4)
model = TTAStandardYOLO(model_path=manifest['weights'],
    classes_path=str(Path(manifest['project'])/'model_data/rdd_classes.txt'),
    phi='s',input_shape=[640,640],confidence=.001,nms_iou=.5,letterbox_image=False,cuda=True)
records = []
for domain in manifest['domains']:
    folder = Path(manifest['project'])/'datasets/RDD2022'/domain
    image_id = (folder/'ImageSets/Main/test_all.txt').read_text().split()[0]
    with Image.open(folder/'JPEGImages'/f'{image_id}.jpg') as image:
        standard = StandardConfidenceYOLO.predict(model,image)
        single = model.predict_views(image,[(640,False)])
        tta = model.predict(image)
    assert len(standard)==len(single)
    single_error = 0.
    for a,b in zip(standard,single):
        assert a['category']==b['category']
        single_error = max(single_error,abs(a['score']-b['score']),max(abs(u-v) for u,v in zip(a['bbox'],b['bbox'])))
    assert single_error<=1e-6
    saved = []
    for line in (Path(manifest['run'])/'testing'/domain/'detection-results'/f'{image_id}.txt').read_text().splitlines():
        category,score,*box = line.split()
        saved.append(dict(category=model.class_names.index(category),score=float(score),bbox=list(map(float,box))))
    assert len(saved)==len(single)
    historical_error = 0.
    for a,b in zip(saved,single):
        assert a['category']==b['category']
        historical_error = max(historical_error,abs(a['score']-b['score']),max(abs(u-v) for u,v in zip(a['bbox'],b['bbox'])))
    assert historical_error<=.01,(domain,historical_error)
    assert all(np.isfinite([p['score']]+p['bbox']).all() for p in tta)
    records.append(dict(domain=domain,image=image_id,single_view_max_error=single_error,
                        historical_max_error=historical_error,tta_detections=len(tta)))
    print('VERIFIED',domain,flush=True)
write(SUITE/'verification.json',dict(passed=True,selected_epoch=30,strict_load=True,
    one_view_reproduced=True,flip_and_shared_nms_checked=True,gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],
    tta_views=6,checks=records))
print('J02_TTA_PREFLIGHT_PASSED',flush=True)
