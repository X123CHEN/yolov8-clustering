"""Train-BN, shared-forward source gradient counterfactuals for augmented views."""
import argparse,gc,json,os,sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from common import ROOT,read,write,csv_write


def cosine(a,b):
    n=float(a.norm()*b.norm());return float((a*b).sum())/n if n else None


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--experiment',choices=['C08','C09'],required=True);tag=parser.parse_args().experiment
    cfg=read(ROOT/'diagnosis_config.json');out=ROOT/tag;assert not (out/'completion.json').exists();out.mkdir(exist_ok=True)
    assert int(os.environ['CUDA_VISIBLE_DEVICES']) in [0,1,4,5]
    torch.set_num_threads(2);torch.manual_seed(11);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    sys.path.insert(0,cfg['source_snapshot'])
    from nets.yolo import YoloBody
    from nets.yolo_training import Loss
    from utils.dataloader import YoloDataset_eval,yolo_dataset_collate_eval
    from new_experiments.component_ablation.background_domain import background_mask,background_statistics
    from new_experiments.component_ablation.latent_domain import membership,distances
    from new_experiments.component_ablation.discriminator import KWayDiscriminator,GradientReverse,dann_coefficient
    run=Path(cfg['runs'][tag]);state=torch.load(run/'best_training_state.pt',map_location='cpu');assert state['epoch']==28
    model=YoloBody([640,640],4,'s',pretrained=False).cuda().eval().requires_grad_(False);model.load_state_dict(state['model'],strict=True)
    head=KWayDiscriminator(2,input_channels=512).cuda().train().requires_grad_(False);head.load_state_dict(state['discriminators'][0],strict=True)
    coeff=dann_coefficient(state['global_step'],state['config']['epochs']*state['config']['steps_per_epoch']);weight=state['config']['adversarial_weight'];trainfile=Path(state['config']['train_txt']);del state;gc.collect()
    cache=np.load(Path(cfg['augmentation_targets'])/tag/'target_cache.npz');ids=cache['image_indices'].tolist();paths=read(cfg['metadata']);assert len(ids)==96
    versions=dict(actual_cached_q25=cache['cached_q'],current_original_q=cache['current_view_q'][:,0],current_augmented_q=cache['current_view_q'][:,2]);assert all(np.isfinite(q).all() for q in versions.values())
    records={str(Path(part.split()[0]).resolve()):part for line in trainfile.read_text().splitlines() for part in line.split('&') if part.strip()}
    base=YoloDataset_eval([records[p] for p in paths],[640,640],4,epoch_length=100,mosaic=False,mixup=False,mosaic_prob=0,mixup_prob=0,train=True,special_aug_ratio=0)
    class Images(Dataset):
        def __len__(self):return len(ids)
        def __getitem__(self,row):
            index=ids[row];np.random.seed(11+index);image,box=base.get_random_data(records[paths[index]],[640,640],random=True);mask=background_mask(box,640,640)
            image=np.asarray(image,dtype=np.float32).transpose(2,0,1)/np.float32(255.);box=np.asarray(box,dtype=np.float32);labels=np.zeros((len(box),6))
            if len(box):
                box[:,:4]/=640;box[:,2:4]-=box[:,:2];box[:,:2]+=box[:,2:4]/2;labels[:,1]=box[:,-1];labels[:,2:]=box[:,:4]
            return image,labels,mask
    def collate(batch):
        images,labels=yolo_dataset_collate_eval([(i,l) for i,l,_ in batch]);return images,labels,torch.stack([m for _,_,m in batch])
    loader=DataLoader(Images(),batch_size=12,shuffle=False,num_workers=2,collate_fn=collate,generator=torch.Generator().manual_seed(11));loss_fn=Loss(model);rows=[];cohort=[]
    def leaf(_m,_i,f):return (f[0].detach(),f[1].detach(),f[2].detach().requires_grad_(True))
    handle=None
    for batch,(images,labels,masks) in enumerate(loader):
        images=images.cuda();labels=labels.cuda();first=batch*12
        if batch==0:
            with torch.inference_mode():
                f=model.backbone(images)[0];raw=background_statistics(f,masks.cuda()).cpu().numpy();z=(raw.astype(np.float64)-cache['mean'])/cache['scale'];q=membership(distances(z,cache['centers']),float(cache['temperature']))
                assert np.allclose(q,versions['current_augmented_q'][:12],atol=1e-6,rtol=1e-5)
            write(out/'view_verification.json',dict(passed=True,first12_source_augmented_targets_match_round25=True))
            model.train();handle=model.backbone.register_forward_hook(leaf)
        buffers=[{k:v.clone() for k,v in module.named_buffers()} for module in [model,head]]
        outputs=model(images);f=outputs[5];detection=loss_fn(outputs[:5],labels);dg=torch.autograd.grad(detection,f,retain_graph=True)[0].detach();logp=head(GradientReverse.apply(f,coeff)).log_softmax(1);grads={}
        for version,fullq in versions.items():
            target=torch.from_numpy(fullq[first:first+len(images)].astype(np.float32)).cuda().detach();ce=-(target*logp).sum(1).mean();g=torch.autograd.grad(weight*ce,f,retain_graph=True)[0].detach();grads[version]=g
            rows.append(dict(batch=batch,version=version,images=len(images),rois=len(labels),weighted_ce=float(weight*ce),detection_loss=float(detection),domain_gradient_norm=float(g.norm()),detection_gradient_norm=float(dg.norm()),domain_detection_norm_ratio=float(g.norm()/dg.norm()),domain_detection_cosine=cosine(g,dg),cosine_with_cached_domain_gradient=cosine(g,grads['actual_cached_q25'])))
        with torch.no_grad():
            for module,saved in zip([model,head],buffers):
                for k,v in module.named_buffers():v.copy_(saved[k])
        cohort.append(dict(batch=batch,image_indices=ids[first:first+len(images)],rois=len(labels)));print('AUGMENTED_GRADIENT_BATCH',tag,batch,flush=True)
        del outputs,f,detection,dg,logp,grads,g,ce,buffers
    handle.remove();csv_write(out/'paired_gradients.csv',rows);write(out/'source_batches.json',cohort)
    write(out/'completion.json',dict(complete=True,experiment=tag,source_only=True,images=96,batches=8,optimizer_updates=0,Student_and_head_mode='train BN; local buffers restored each batch',coefficient=coeff,adversarial_weight=weight,single_forward_per_batch=True,targets_detached=True,view_verified=True,unseen_used=False,torch=torch.__version__,numpy=np.__version__,gpu=os.environ['CUDA_VISIBLE_DEVICES'],limitation='instantaneous feat3 gradients on fixed grouping and new draws, not historical training or parameter-space causal benefit'))


if __name__=='__main__':main()
