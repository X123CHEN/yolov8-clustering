"""Multi-scale horizontal-flip detection with one shared class-wise NMS."""
import numpy as np
import torch
from utils.utils import cvtColor,preprocess_input,resize_image
from new_experiments.component_ablation.evaluation import StandardConfidenceYOLO
from new_experiments.component_ablation.standard_utils_bbox import DecodeBox


def undo_horizontal_flip(prediction):
    restored=prediction.clone()
    restored[:,:,0]=1-restored[:,:,0]
    return restored


class TTAStandardYOLO(StandardConfidenceYOLO):
    @torch.no_grad()
    def predict_views(self,image,views):
        image_shape=np.array(np.shape(image)[0:2]);image=cvtColor(image);candidates=[]
        for size,flip in views:
            resized=resize_image(image,(size,size),self.letterbox_image)
            data=np.expand_dims(np.transpose(preprocess_input(np.asarray(resized,dtype=np.float32)),(2,0,1)),0)
            tensor=torch.from_numpy(data).cuda()
            if flip:tensor=torch.flip(tensor,dims=[3])
            decoded=DecodeBox(self.num_classes,[size,size]).decode_box(self.net(tensor))
            if flip:decoded=undo_horizontal_flip(decoded)
            candidates.append(decoded)
        combined=torch.cat(candidates,dim=1)
        results=self.bbox_util.non_max_suppression(combined,self.num_classes,self.input_shape,image_shape,
                    self.letterbox_image,conf_thres=self.confidence,nms_thres=self.nms_iou)
        if results[0] is None:return []
        rows=results[0].detach().cpu().numpy() if torch.is_tensor(results[0]) else np.asarray(results[0])
        predictions=[]
        for top,left,bottom,right,score,category in rows:
            if not np.isfinite([top,left,bottom,right,score]).all():raise ValueError('Nonfinite prediction')
            if right<=left or bottom<=top:continue
            predictions.append(dict(category=int(category),score=float(score),bbox=[float(left),float(top),float(right),float(bottom)]))
        return predictions

    def predict(self,image):
        return self.predict_views(image,[(size,flip) for size in [512,640,768] for flip in [False,True]])
