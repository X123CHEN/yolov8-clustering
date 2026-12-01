"""Paired whole/GT-foreground/background feat1 descriptors of frozen source models."""
import argparse,json,math,os,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from common import ROOT,read,write,metadata
from source_roi import SourceImages


def masked_descriptor(feature,mask):
    flat=feature.flatten(2);weights=mask.flatten(1).to(flat.dtype);count=weights.sum(1)
    mean=(flat*weights[:,None,:]).sum(2)/count.clamp_min(1)[:,None]
    var=((flat-mean[:,:,None]).square()*weights[:,None,:]).sum(2)/(count-1).clamp_min(1)[:,None]
    vector=torch.cat([mean,var.clamp_min(0).sqrt()],1)
    return vector.masked_fill((count<2)[:,None],float('nan')),count


def mask_unit():
    torch.manual_seed(11);f=torch.randn(2,3,4,4);m=torch.zeros(2,4,4,dtype=torch.bool);m[0,:2,:2]=True;m[1,0,0]=True
    d,n=masked_descriptor(f,m);explicit=f[0,:,:2,:2].flatten(1)
    assert torch.allclose(d[0],torch.cat([explicit.mean(1),explicit.std(1,correction=1)]),atol=1e-7)
    assert torch.isnan(d[1]).all() and n.tolist()==[4,1]
    full,_=masked_descriptor(f,torch.ones_like(m));assert torch.allclose(full,torch.cat([f.mean((2,3)),f.std((2,3),correction=1)],1),atol=1e-7)
    return dict(masked_mean_std_matches_explicit=True,sample_correction=1,insufficient_region_marked_nan=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--experiment',choices=['T02','M04'],required=True);a=parser.parse_args()
    out=ROOT/a.experiment;assert not (out/'extraction_complete.json').exists();out.mkdir(exist_ok=True)
    cfg=read(ROOT/'diagnosis_config.json');entry=cfg['experiments'][a.experiment];study=ROOT.parent/'semantic_conditional_study_20261106'
    assert int(os.environ['CUDA_VISIBLE_DEVICES']) in read(study/'autonomous_execution_policy.json')['allowed_gpus']
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.set_num_threads(2);torch.manual_seed(11);np.random.seed(11);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    write(out/'descriptor_verification.json',mask_unit())
    sys.path.insert(0,entry['source_snapshot']);from nets.yolo import YoloBody
    model=YoloBody([640,640],4,'s',pretrained=False).cuda().eval();model.load_state_dict(torch.load(entry['weights'],map_location='cpu'),strict=True)
    paths=read(ROOT/'image_index.json');assert paths==read(Path(entry['run'])/'domain_cache/image_index.json')
    meta=metadata();loader=DataLoader(SourceImages(paths),batch_size=12,shuffle=False,num_workers=4,pin_memory=True,generator=torch.Generator().manual_seed(11))
    chunks={name:[] for name in ['whole','foreground','background']};area=[];counts=[];excluded=[];started=time.monotonic()
    for step,(images,ids,widths,heights) in enumerate(loader):
        fg=torch.zeros(len(ids),80,80,dtype=torch.bool,device='cuda');category=np.zeros((len(ids),4),dtype=np.int64)
        for local,(idx,w,h) in enumerate(zip(ids.tolist(),widths.tolist(),heights.tolist())):
            for j,box in enumerate(json.loads(meta[paths[idx]]['boxes_json'])):
                x1,y1,x2,y2,cls=box;x1,x2=np.clip([x1,x2],0,w)/w;y1,y2=np.clip([y1,y2],0,h)/h
                if x2<=x1 or y2<=y1:excluded.append(dict(image_index=idx,box_index=j));continue
                left=min(79,max(0,math.floor(x1*80)));top=min(79,max(0,math.floor(y1*80)))
                right=min(80,max(left+1,math.ceil(x2*80)));bottom=min(80,max(top+1,math.ceil(y2*80)))
                fg[local,top:bottom,left:right]=True;category[local,int(cls)]+=1
        with torch.inference_mode():
            x=images.cuda(non_blocking=True);feature=model.backbone.dark3(model.backbone.dark2(model.backbone.stem(x)))
            assert tuple(feature.shape[1:])==(128,80,80)
            if step==0:
                assert torch.equal(feature,model.backbone(x)[0]) and torch.equal(feature,model(x)[7])
            chunks['whole'].append(torch.cat([feature.mean((2,3)),feature.std((2,3),correction=1)],1).cpu().numpy())
            for name,mask in [('foreground',fg),('background',~fg)]:
                d,n=masked_descriptor(feature,mask);chunks[name].append(d.cpu().numpy())
            area.extend(fg.sum((1,2)).cpu().tolist());counts.extend(category.tolist())
        if step%100==0:print('REGION_FEATURES',a.experiment,min((step+1)*12,len(paths)),len(paths),flush=True)
    for name,parts in chunks.items():
        x=np.concatenate(parts);assert x.shape==(12742,256);np.save(out/f'{name}.npy',x)
    n_fg=np.asarray(area);n_bg=6400-n_fg;valid=(n_fg>=2)&(n_bg>=2)
    for name in ['whole','foreground','background']:assert np.isfinite(np.load(out/f'{name}.npy')[valid]).all()
    np.savez(out/'region_metadata.npz',foreground_cells=n_fg,background_cells=n_bg,common_valid=valid,category_counts=np.asarray(counts),countries=np.asarray([meta[p]['country'] for p in paths]))
    write(out/'excluded_boxes.json',excluded)
    write(out/'extraction_complete.json',dict(complete=True,experiment=a.experiment,source_only=True,images=len(paths),weights=entry['weights'],source_snapshot=entry['source_snapshot'],checkpoint_epoch=read(Path(entry['run'])/'best_checkpoint.json')['epoch'],weights_kind='source-validation-selected detection EMA',feature_shape=[128,80,80],descriptor_dimension=256,common_valid_images=int(valid.sum()),foreground_invalid=int((n_fg<2).sum()),background_invalid=int((n_bg<2).sum()),foreground_fraction_quantiles=np.quantile(n_fg/6400,[0,.01,.25,.5,.75,.99,1]).tolist(),student_updates=0,head_updates=0,seconds=time.monotonic()-started,gpu=os.environ['CUDA_VISIBLE_DEVICES'],numpy=np.__version__,torch=torch.__version__))
    print('REGION_EXTRACTION_COMPLETE',a.experiment,int(valid.sum()),flush=True)


if __name__=='__main__':main()
