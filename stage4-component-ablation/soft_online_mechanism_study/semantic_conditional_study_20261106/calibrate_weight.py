"""Fix the one auxiliary weight using initialization source gradients, not AP."""
import difflib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from common import ROOT, experiments, metadata, read, write, csv_write
from extract_roi import SourceImages


def main():
    assert int(os.environ['CUDA_VISIBLE_DEVICES']) in read(ROOT/'autonomous_execution_policy.json')['allowed_gpus']
    assert torch.cuda.device_count()==1
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    snapshot=ROOT/'model_validation/source_snapshot'
    sys.path.insert(0,str(snapshot))
    from nets.yolo import YoloBody
    from utils.utils import seed_everything,init_weights
    from new_experiments.component_ablation.discriminator import KWayDiscriminator
    from new_experiments.component_ablation.latent_domain import soft_domain_loss
    from new_experiments.component_ablation.class_conditional import ConditionalROIDiscriminator,conditional_roi_loss
    seed_everything(11)
    model=YoloBody([640,640],4,'s',pretrained=False).cuda().train()
    original=read(experiments()['M04']/'run_config.json')
    state=torch.load(original['initial_weights'],map_location='cpu')
    model.load_state_dict({k:v for k,v in state.items() if k in model.state_dict() and v.shape==model.state_dict()[k].shape},strict=False)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(111)
        image_head=KWayDiscriminator(2,input_channels=512).cuda()
        init_weights(image_head,'xavier')
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(211)
        roi_head=ConditionalROIDiscriminator().cuda()
    image_head.train();roi_head.train()
    paths=read(ROOT/'image_index.json');meta=metadata()
    sampled=np.random.default_rng(11).permutation(len(paths))[:96].tolist()
    loader=DataLoader(Subset(SourceImages(paths),sampled),batch_size=12,shuffle=False,num_workers=4,
        generator=torch.Generator().manual_seed(11),pin_memory=True)
    with np.load(experiments()['M04']/'domain_cache/epoch_000.npz') as c: soft=c['soft'].copy()
    rows=[]
    for step,(images,indices,widths,heights) in enumerate(loader):
        targets=[]
        for b,(idx,w,h) in enumerate(zip(indices.tolist(),widths.tolist(),heights.tolist())):
            for x1,y1,x2,y2,cls in json.loads(meta[paths[idx]]['boxes_json']):
                x1,x2=np.clip([x1,x2],0,w)/w;y1,y2=np.clip([y1,y2],0,h)/h
                if x2<=x1 or y2<=y1:continue
                targets.append([b,cls,(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1])
        f=model.backbone(images.cuda())[2]
        q=torch.from_numpy(soft[indices.numpy()]).cuda()
        target=torch.tensor(targets,dtype=torch.float32,device='cuda')
        image_loss,_=soft_domain_loss(image_head,f,q,1.)
        roi_loss,stats=conditional_roi_loss(roi_head,f,target,q,1.)
        gi=torch.autograd.grad(image_loss,f,retain_graph=True)[0]
        gr=torch.autograd.grad(roi_loss,f)[0]
        rows.append(dict(batch=step,image_grad_norm=float(gi.norm()),conditional_grad_norm=float(gr.norm()),
            image_ce=float(image_loss),conditional_ce=float(roi_loss),rois=stats['rois']))
    old=original['adversarial_weight']
    a=float(np.median([r['image_grad_norm'] for r in rows]));b=float(np.median([r['conditional_grad_norm'] for r in rows]))
    weight=old*a/b
    assert len(rows)==8 and np.isfinite(weight) and weight>0
    suite=ROOT/'model_validation'
    csv_write(suite/'weight_calibration.csv',rows)
    write(suite/'weight_calibration.json',dict(conditional_weight=weight,original_weight=old,
        image_norm_median=a,conditional_norm_median=b,images=96,batches=8,seed=11,
        sampled_image_indices=sampled,sampled_paths=[paths[i] for i in sampled],
        rule='original_weight * median(image_CE_grad_norm) / median(ROI_CE_grad_norm)',
        feature='feat3',GRL=1.,mode='initialization train mode; no optimizer updates; BatchNorm changes in-memory calibration copies only',
        validation_used=False,unseen_used=False,gpu=os.environ['CUDA_VISIBLE_DEVICES']))
    name='C01_online_class_conditional'
    cfg=read(suite/'configs'/f'{name}.json');cfg['conditional_adversarial_weight']=weight
    write(suite/'configs'/f'{name}.json',cfg)
    baseline=experiments()['M04'].parent/'source_snapshot'
    configurations={path.stem:read(path) for path in sorted((suite/'configs').glob('*.json'))}
    (snapshot/'component_config.py').write_text((baseline/'component_config.py').read_text()+'\nEXPERIMENTS.update('+repr(configurations)+')\n')
    patch=[]
    for rel in ['component_config.py','new_experiments/component_ablation/training.py']:
        patch.extend(difflib.unified_diff((baseline/rel).read_text().splitlines(True),(snapshot/rel).read_text().splitlines(True),fromfile='M04/'+rel,tofile='C01/'+rel))
    (suite/'source_changes.patch').write_text(''.join(patch))
    print('FIXED_CONDITIONAL_WEIGHT',weight,'image_norm',a,'conditional_norm',b,flush=True)


if __name__=='__main__':main()
