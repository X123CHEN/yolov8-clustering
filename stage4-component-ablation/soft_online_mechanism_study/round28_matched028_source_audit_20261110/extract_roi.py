"""Frozen best detection EMA: shared-image global and GT-box backbone features."""
import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

from common import ROOT, experiments, metadata, read, write


class SourceImages(Dataset):
    def __init__(self, paths):
        self.paths=paths

    def __len__(self): return len(self.paths)

    def __getitem__(self,i):
        with Image.open(self.paths[i]) as image:
            image=image.convert('RGB')
            w,h=image.size
            array=np.asarray(image.resize((640,640),Image.Resampling.BICUBIC),dtype=np.float32)/np.float32(255.)
        return torch.from_numpy(array.transpose(2,0,1).copy()),i,w,h


def pool(feature, boxes):
    # Box mean uses exactly the integer y/x bounds of preserved pooled_objects.
    output=[]
    h,w=feature.shape[-2:]
    targets=torch.tensor([[i,0,(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1]
        for i,x1,y1,x2,y2 in boxes],dtype=torch.float32)
    for batch_index,_,cx,cy,bw,bh in targets.tolist():
        x1,y1,x2,y2=cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2
        left=min(w-1,max(0,math.floor(x1*w)))
        top=min(h-1,max(0,math.floor(y1*h)))
        right=min(w,max(left+1,math.ceil(x2*w)))
        bottom=min(h,max(top+1,math.ceil(y2*h)))
        output.append(feature[int(batch_index),:,top:bottom,left:right].mean((1,2)))
    return torch.stack(output) if output else feature.new_empty((0,feature.shape[1]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',required=True)
    args=parser.parse_args()
    assert int(os.environ['CUDA_VISIBLE_DEVICES']) in read(Path('/data4/czh/yolov8-cluster/yolov8-hard-clustering/stage4-component-ablation/soft_online_mechanism_study/semantic_conditional_study_20261106/autonomous_execution_policy.json'))['allowed_gpus']
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.set_num_threads(2)
    torch.manual_seed(11);np.random.seed(11)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    folder=experiments()[args.experiment]
    snapshot=folder.parent/'source_snapshot'
    sys.path.insert(0,str(snapshot))
    from nets.yolo import YoloBody
    model=YoloBody([640,640],4,'s',pretrained=False).cuda().eval()
    diagnostic=read(ROOT/'diagnosis_config.json')
    state=torch.load(diagnostic['checkpoint'],map_location='cpu')
    assert state['epoch']==28 and state['ema_updates']==28*1062 and state['last_assignment_epoch']==27
    model.load_state_dict(state['ema'],strict=True)
    del state
    paths=read(ROOT/'image_index.json')
    config=read(folder/'run_config.json')
    training_paths=sorted({str(Path(part.split()[0]).resolve()) for line in Path(config['train_txt']).read_text().splitlines()
        for part in line.split('&') if part.strip()})
    assert paths==training_paths
    cache_index=folder/'domain_cache/image_index.json'
    if cache_index.exists():
        assert paths==read(cache_index)
    meta=metadata()
    loader=DataLoader(SourceImages(paths),batch_size=12,shuffle=False,num_workers=4,
        pin_memory=True,generator=torch.Generator().manual_seed(11))
    image_chunks={2:[],3:[]};roi_chunks={2:[],3:[]};roi_index=[];excluded=[]
    started=time.monotonic()
    for step,(images,indices,widths,heights) in enumerate(loader):
        boxes=[]
        for batch_index,(idx,width,height) in enumerate(zip(indices.tolist(),widths.tolist(),heights.tolist())):
            for j,box in enumerate(json.loads(meta[paths[idx]]['boxes_json'])):
                x1,y1,x2,y2,cls=box
                x1,x2=np.clip([x1,x2],0,width)/width
                y1,y2=np.clip([y1,y2],0,height)/height
                if x2<=x1 or y2<=y1:
                    excluded.append(dict(image_index=idx,box_index=j,box=box,reason='nonpositive clipped width/height'))
                    continue
                boxes.append([batch_index,x1,y1,x2,y2])
                roi_index.append(dict(image_index=idx,image=paths[idx],box_index=j,category=int(cls),
                    xyxy_normalized=[float(x1),float(y1),float(x2),float(y2)],
                    source_size=[width,height]))
        with torch.inference_mode():
            _,f2,f3=model.backbone(images.cuda(non_blocking=True))
            for layer,feature in [(2,f2),(3,f3)]:
                assert tuple(feature.shape[1:]) == ((256,40,40) if layer==2 else (512,20,20))
                image_chunks[layer].append(torch.cat([feature.mean((2,3)),feature.std((2,3),correction=1)],1).cpu().numpy())
                roi_chunks[layer].append(pool(feature,boxes).cpu().numpy())
        if step%100==0: print(args.experiment,min((step+1)*12,len(paths)),len(paths),flush=True)
    out=ROOT/'features'/args.experiment
    out.mkdir(parents=True,exist_ok=True)
    for layer in [2,3]:
        image_array=np.concatenate(image_chunks[layer]);roi_array=np.concatenate(roi_chunks[layer])
        assert len(image_array)==12742 and len(roi_array)==len(roi_index)
        assert np.isfinite(image_array).all() and np.isfinite(roi_array).all()
        np.save(out/f'image_feat{layer}.npy',image_array)
        np.save(out/f'roi_feat{layer}.npy',roi_array)
    write(out/'roi_index.json',roi_index)
    write(out/'excluded_boxes.json',excluded)
    write(out/'completion.json',dict(experiment=args.experiment,
        weights=diagnostic['checkpoint'],epoch=28,
        weights_kind='matched-epoch detection EMA; source audit only',formal_selected_weight=False,source_snapshot=str(snapshot),images=len(paths),rois=len(roi_index),
        source_order='sorted canonical paths from preserved run_config train_txt',
        excluded_degenerate_boxes=len(excluded),image_index=str(ROOT/'image_index.json'),
        layers=dict(feat2=[256,40,40],feat3=[512,20,20]),
        pooling='GT clipped normalized xyxy -> floor/ceil feature grid -> unnormalized channel mean',
        image_pooling='channel mean and std correction=1',
        preprocessing='RGB BICUBIC direct resize640, float32 /255, no augmentation',
        gpu=os.environ['CUDA_VISIBLE_DEVICES'],seed=11,
        torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),
        seconds=time.monotonic()-started,source_only=True,optimizer_updates=0))
    print('COMPLETE',args.experiment,'rois',len(roi_index),flush=True)


if __name__=='__main__': main()
