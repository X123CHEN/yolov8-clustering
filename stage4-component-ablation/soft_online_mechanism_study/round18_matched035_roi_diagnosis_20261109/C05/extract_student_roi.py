"""Extract the source-validation-selected paired C05 Student ROI input."""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import ROOT,read,write,metadata
from source_roi import SourceImages,pool


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--anchor',choices=['refresh035_before'],required=True)
    args=parser.parse_args()
    config=read(ROOT/'diagnosis_config.json');study=Path(config['C01_study']);run=Path(config['evaluated_run'])
    out=ROOT/args.anchor
    assert not (out/'completion.json').exists()
    out.mkdir(exist_ok=True)
    assert int(os.environ['CUDA_VISIBLE_DEVICES']) in read(study/'autonomous_execution_policy.json')['allowed_gpus']
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.set_num_threads(2);torch.manual_seed(11);np.random.seed(11)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    sys.path.insert(0,config['source_snapshot'])
    from nets.yolo import YoloBody
    from utils.comparison_training import pooled_objects
    from new_experiments.component_ablation.class_conditional import ConditionalROIDiscriminator
    checkpoint=Path(config['anchors'][args.anchor]);state=torch.load(checkpoint,map_location='cpu')
    epoch=state['epoch']
    if args.anchor=='refresh035_before':assert epoch==35 and state['latent_domain']['last_refresh_epoch']==25
    model=YoloBody([640,640],4,'s',pretrained=False).cuda().eval()
    model.load_state_dict(state['model'],strict=True)
    head=ConditionalROIDiscriminator().cpu().eval();head.load_state_dict(state['conditional_head'],strict=True)
    torch.save(head.state_dict(),out/'roi_head.pt')
    np.save(out/'actual_soft_targets.npy',np.asarray(state['latent_domain']['soft']))
    refresh_epoch=state['latent_domain']['last_refresh_epoch']
    del state;gc.collect()
    paths=read(study/'image_index.json');assert paths==read(run/'domain_cache/image_index.json')
    meta=metadata();countries=[meta[p]['country'] for p in paths]
    loader=DataLoader(SourceImages(paths),batch_size=12,shuffle=False,num_workers=4,pin_memory=True,
                      generator=torch.Generator().manual_seed(11))
    chunks=[];roi_index=[];excluded=[];started=time.monotonic()
    for step,(images,indices,widths,heights) in enumerate(loader):
        boxes=[];target_rows=[]
        for local,(idx,width,height) in enumerate(zip(indices.tolist(),widths.tolist(),heights.tolist())):
            for j,box in enumerate(json.loads(meta[paths[idx]]['boxes_json'])):
                x1,y1,x2,y2,cls=box
                x1,x2=np.clip([x1,x2],0,width)/width;y1,y2=np.clip([y1,y2],0,height)/height
                if x2<=x1 or y2<=y1:
                    excluded.append(dict(image_index=idx,box_index=j,box=box));continue
                boxes.append([local,x1,y1,x2,y2])
                target_rows.append([local,int(cls),(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1])
                roi_index.append(dict(image_index=idx,image=paths[idx],box_index=j,category=int(cls),
                    xyxy_normalized=[float(x1),float(y1),float(x2),float(y2)],source_size=[width,height]))
        with torch.inference_mode():
            feature=model.backbone(images.cuda(non_blocking=True))[2]
            embedding=pool(feature,boxes)
            if step==0:
                # Check that this cache is the actual training ROI input, including rounding.
                target=torch.tensor(target_rows,dtype=torch.float32,device='cuda')
                assert torch.equal(embedding,pooled_objects(feature,target))
                full=model(images.cuda())[5]
                assert torch.equal(full,feature)
                write(out/'feature_definition_verification.json',dict(passed=True,training_roi_pool_equal=True,
                    backbone_matches_forward_feat3=True,paired_student_checkpoint=str(checkpoint)))
                del full
            chunks.append(embedding.cpu().numpy())
        if step%100==0:print('STUDENT_ROI',args.anchor,min((step+1)*12,len(paths)),len(paths),flush=True)
    features=np.concatenate(chunks)
    assert features.shape==(27475,512) and np.isfinite(features).all()
    assert roi_index==read(study/'features/C01/roi_index.json')
    np.save(out/'roi_feat3.npy',features)
    write(out/'roi_index.json',roi_index);write(out/'excluded_boxes.json',excluded);write(out/'image_countries.json',countries)
    write(out/'completion.json',dict(complete=True,anchor=args.anchor,checkpoint=str(checkpoint),checkpoint_epoch=epoch,
        last_refresh_epoch=refresh_epoch,source_snapshot=config['source_snapshot'],model_kind='paired Student and ROI head',
        images=len(paths),rois=len(roi_index),excluded_boxes=len(excluded),source_only=True,unseen_used=False,
        optimizer_updates=0,preprocessing='RGB BICUBIC direct640 /255; eval; no augmentation',
        pooling='feat3 GT box channel mean; identical to training pooled_objects',gpu=os.environ['CUDA_VISIBLE_DEVICES'],
        seconds=time.monotonic()-started,torch=torch.__version__,numpy=np.__version__))
    print('STUDENT_ROI_COMPLETE',args.anchor,flush=True)


if __name__=='__main__':main()
