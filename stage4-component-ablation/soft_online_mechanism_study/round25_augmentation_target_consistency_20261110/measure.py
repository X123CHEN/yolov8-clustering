"""Source-only target sensitivity to the supported detector training augmentation."""
import argparse,gc,json,os,sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset,DataLoader
from common import ROOT,PROJECT,read,write,csv_write,metadata


def js(a,b):
    mid=(a+b)/2
    return .5*((a*np.log(np.maximum(a,1e-30)/np.maximum(mid,1e-30))).sum(1)+(b*np.log(np.maximum(b,1e-30)/np.maximum(mid,1e-30))).sum(1))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--experiment',choices=['C08','C09'],required=True);args=parser.parse_args()
    cfg=read(ROOT/'diagnosis_config.json');out=ROOT/args.experiment;assert not (out/'completion.json').exists();out.mkdir(exist_ok=True)
    assert int(os.environ['CUDA_VISIBLE_DEVICES']) in [0,1,4,5]
    torch.set_num_threads(2);torch.manual_seed(11);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    sys.path.insert(0,cfg['source_snapshot'])
    from nets.yolo import YoloBody
    from utils.dataloader import YoloDataset_eval
    from new_experiments.component_ablation.background_domain import background_mask,background_statistics
    from new_experiments.component_ablation.latent_domain import membership,distances
    run=Path(cfg['runs'][args.experiment]);state=torch.load(run/'best_training_state.pt',map_location='cpu');assert state['epoch']==28
    model=YoloBody([640,640],4,'s',pretrained=False).cuda().eval().requires_grad_(False);model.load_state_dict(state['model'],strict=True)
    paths=read(cfg['metadata']);ids=read(cfg['cohort'])['sampled_image_indices'];assert len(ids)==96 and paths==read(run/'domain_cache/image_index.json')
    qcache=np.asarray(state['latent_domain']['soft'])[ids].copy();centers=np.asarray(state['latent_domain']['centers']).copy();temperature=state['latent_domain']['temperature'];trainfile=Path(state['config']['train_txt']);del state;gc.collect()
    with np.load(run/'refresh_snapshots/fixed_scaler.npz') as f:mean=f['mean'].copy();scale=f['scale'].copy()
    records={str(Path(part.split()[0]).resolve()):part for line in trainfile.read_text().splitlines() for part in line.split('&') if part.strip()};meta=metadata()
    base=YoloDataset_eval([records[p] for p in paths],[640,640],4,epoch_length=100,mosaic=False,mixup=False,mosaic_prob=0,mixup_prob=0,train=True,special_aug_ratio=0)
    class Views(Dataset):
        def __len__(self):return len(ids)
        def __getitem__(self,row):
            index=ids[row];path=paths[index]
            with Image.open(path) as source:
                source=source.convert('RGB');w,h=source.size;original=np.asarray(source.resize((640,640),Image.Resampling.BICUBIC),dtype=np.float32)
            original_mask=background_mask(json.loads(meta[path]['boxes_json']),w,h)
            np.random.seed(11+index);geom,gb=base.get_random_data(records[path],[640,640],hue=0,sat=0,val=0,random=True)
            np.random.seed(11+index);aug,ab=base.get_random_data(records[path],[640,640],random=True)
            assert np.array_equal(gb,ab),'Pair must use identical transformed boxes'
            mask=background_mask(ab,640,640)
            images=np.stack([original,geom,aug]).astype(np.float32).transpose(0,3,1,2)/np.float32(255.)
            return torch.from_numpy(images.copy()),torch.stack([original_mask,mask,mask]),index,len(ab)
    loader=DataLoader(Views(),batch_size=12,shuffle=False,num_workers=2,generator=torch.Generator().manual_seed(11))
    raw=np.full((96,3,256),np.nan,dtype=np.float32);counts=np.zeros((96,3),dtype=np.int64);roi_counts=[];offset=0
    with torch.inference_mode():
        for images,masks,indices,boxes in loader:
            batch=len(images);counts[offset:offset+batch]=masks.sum((2,3)).numpy();roi_counts.extend(boxes.tolist())
            for v in range(3):
                backbone=model.backbone;feature=backbone.dark3(backbone.dark2(backbone.stem(images[:,v].cuda())));mask=masks[:,v].cuda();valid=mask.sum((1,2))>=2
                if valid.any():raw[offset:offset+batch,v][valid.cpu().numpy()]=background_statistics(feature[valid],mask[valid]).cpu().numpy()
            offset+=batch;print('AUGMENTATION_BATCH',args.experiment,offset,flush=True)
    q=np.full((96,3,2),np.nan,dtype=np.float64);valid=np.isfinite(raw).all(2)
    for v in range(3):
        f=(raw[valid[:,v],v].astype(np.float64)-mean)/scale;q[valid[:,v],v]=membership(distances(f,centers),temperature)
    pairs=[('cache_to_current_original',qcache,q[:,0]),('original_to_geometry',q[:,0],q[:,1]),('geometry_to_full_augmentation',q[:,1],q[:,2]),('original_to_full_augmentation',q[:,0],q[:,2]),('cache_to_full_augmentation',qcache,q[:,2])]
    rows=[];summary=[]
    for name,a,b in pairs:
        good=np.isfinite(a).all(1)&np.isfinite(b).all(1);values=js(a[good],b[good]);flip=a[good].argmax(1)!=b[good].argmax(1);entropy=-(b[good]*np.log(np.maximum(b[good],1e-30))).sum(1)
        rng=np.random.default_rng(11);boots=rng.integers(0,len(values),size=(200,len(values)));lo,hi=np.quantile(values[boots].mean(1),[.025,.975])
        summary.append(dict(comparison=name,images=int(good.sum()),invalid_images=int((~good).sum()),mean_js=float(values.mean()),js_ci_low=float(lo),js_ci_high=float(hi),hard_flip_rate=float(flip.mean()),mean_destination_entropy=float(entropy.mean())))
        for index,j,f,e in zip(np.array(ids)[good],values,flip,entropy):rows.append(dict(image_index=int(index),comparison=name,js=float(j),hard_flip=bool(f),destination_entropy=float(e)))
    csv_write(out/'per_image.csv',rows);csv_write(out/'summary.csv',summary);np.savez_compressed(out/'target_cache.npz',image_indices=ids,cached_q=qcache,raw_background_style=raw,background_cells=counts,current_view_q=q,centers=centers,temperature=temperature,mean=mean,scale=scale)
    write(out/'source_cohort.json',dict(image_indices=ids,paths=[paths[i] for i in ids],augmented_ROI_counts=roi_counts,invalid_view_image_ids={str(v):np.array(ids)[~valid[:,v]].tolist() for v in range(3)},seed_per_image='11 + source_index'))
    write(out/'completion.json',dict(complete=True,experiment=args.experiment,checkpoint=str(run/'best_training_state.pt'),selected_epoch=28,last_refresh=25,images=96,views=3,source_only=True,optimizer_updates=0,source_snapshot=cfg['source_snapshot'],actual_dataset='YoloDataset_eval.get_random_data',geometry_pair_boxes_identical=True,fixed_S0_T0_and_centers=True,unseen_used=False,gpu=os.environ['CUDA_VISIBLE_DEVICES'],torch=torch.__version__,numpy=np.__version__,limitations='fixed eval Student, deterministic draws from supported train transform, not the historical augmented minibatches; sensitivity is not wrong labels or harmful gradients'))
    print('AUGMENTATION_COMPLETE',args.experiment,summary,flush=True)


if __name__=='__main__':main()
