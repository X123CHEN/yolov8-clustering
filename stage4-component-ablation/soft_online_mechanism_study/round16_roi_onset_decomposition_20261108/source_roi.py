"""Shared source preprocessing and GT ROI pooling for paired Student inputs."""
import math

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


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

