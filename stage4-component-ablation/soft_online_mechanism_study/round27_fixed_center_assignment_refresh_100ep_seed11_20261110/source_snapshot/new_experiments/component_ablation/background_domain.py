"""Source-GT-box-complement feat1 statistics for Online target refresh only."""
import csv,json,math
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset,DataLoader
from new_experiments.component_ablation.latent_domain import isolated_random_state


def background_mask(boxes,width,height):
    foreground=torch.zeros((80,80),dtype=torch.bool)
    for box in boxes:
        x1,y1,x2,y2=box[:4];x1,x2=np.clip([x1,x2],0,width)/width;y1,y2=np.clip([y1,y2],0,height)/height
        if x2<=x1 or y2<=y1:continue
        left=min(79,max(0,math.floor(x1*80)));top=min(79,max(0,math.floor(y1*80)))
        right=min(80,max(left+1,math.ceil(x2*80)));bottom=min(80,max(top+1,math.ceil(y2*80)))
        foreground[top:bottom,left:right]=True
    return ~foreground


def background_statistics(feature,mask):
    flat=feature.flatten(2);weight=mask.flatten(1).to(flat.dtype);count=weight.sum(1)
    assert (count>=2).all(),'Source background needs at least two feature cells'
    mean=(flat*weight[:,None,:]).sum(2)/count[:,None]
    var=((flat-mean[:,:,None]).square()*weight[:,None,:]).sum(2)/(count-1)[:,None]
    return torch.cat([mean,var.clamp_min(0).sqrt()],1)


class BackgroundImages(Dataset):
    def __init__(self,paths,project):
        self.paths=list(paths)
        with (Path(project)/'stage0-latent_domain_analysis/features/metadata.csv').open() as f:
            self.boxes={str(Path(r['image_path']).resolve()):json.loads(r['boxes_json']) for r in csv.DictReader(f)}
        assert set(self.paths)==set(self.boxes)

    def __len__(self):return len(self.paths)

    def __getitem__(self,index):
        with Image.open(self.paths[index]) as im:
            im=im.convert('RGB');w,h=im.size;mask=background_mask(self.boxes[self.paths[index]],w,h)
            array=np.asarray(im.resize((640,640),Image.Resampling.BICUBIC),dtype=np.float32)/np.float32(255.)
        return torch.from_numpy(array.transpose(2,0,1).copy()),mask


def extract_background_style_features(student,paths,batch_size,workers,project):
    generator=torch.Generator().manual_seed(0)
    loader=DataLoader(BackgroundImages(paths,project),batch_size=batch_size,shuffle=False,num_workers=workers,pin_memory=True,generator=generator)
    modes=[(module,module.training) for module in student.modules()];chunks=[];counts=[]
    try:
        student.eval()
        with isolated_random_state(),torch.inference_mode():
            for step,(images,mask) in enumerate(loader):
                images=images.cuda(non_blocking=True);mask=mask.cuda(non_blocking=True);backbone=student.backbone
                feature=backbone.dark3(backbone.dark2(backbone.stem(images)))
                assert tuple(feature.shape[1:])==(128,80,80)
                vector=background_statistics(feature,mask);chunks.append(vector.cpu().numpy());counts.append(mask.sum((1,2)).cpu().numpy())
                if step%100==0:print('BACKGROUND_STYLE_FEATURES',min((step+1)*batch_size,len(paths)),len(paths),flush=True)
    finally:
        for module,training in modes:module.training=training
    features=np.concatenate(chunks);count=np.concatenate(counts)
    assert features.shape==(len(paths),256) and np.isfinite(features).all() and (count>=2).all()
    return features,count
