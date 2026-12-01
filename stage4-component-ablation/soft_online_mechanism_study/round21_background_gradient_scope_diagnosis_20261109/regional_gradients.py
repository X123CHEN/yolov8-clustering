"""Source-only spatial decomposition of paired Student and domain-head gradients."""
import argparse,gc,json,math,os,sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from common import ROOT,read,write,csv_write,metadata


def measures(g,d):
    gn=float(g.norm());dn=float(d.norm());dot=float((g*d).sum())
    return dict(domain_norm=gn,detection_norm=dn,dot=dot,cosine=dot/(gn*dn) if gn*dn else None,norm_ratio=gn/dn if dn else None)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--anchor',choices=['refresh025_after','selected028'],required=True);args=parser.parse_args()
    cfg=read(ROOT/'diagnosis_config.json');c=Path(cfg['source_batch']);study=ROOT.parent/'semantic_conditional_study_20261106';run=c/'C08_online_background_style';out=ROOT/args.anchor
    assert not (out/'completion.json').exists()
    assert int(os.environ['CUDA_VISIBLE_DEVICES']) in read(study/'autonomous_execution_policy.json')['allowed_gpus']
    torch.set_num_threads(2);torch.manual_seed(11);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    sys.path.insert(0,cfg['source_snapshot']);sys.path.append(str(c))
    from nets.yolo import YoloBody
    from nets.yolo_training import Loss
    from new_experiments.component_ablation.discriminator import KWayDiscriminator,GradientReverse,dann_coefficient
    from extract_roi import SourceImages
    path=run/('refresh_snapshots/epoch_025_after.pt' if args.anchor=='refresh025_after' else 'best_training_state.pt')
    state=torch.load(path,map_location='cpu');config=state['config'];q=np.asarray(state['latent_domain']['soft']).copy();step=state['global_step'];coeff=dann_coefficient(step,100*config['steps_per_epoch'])
    model=YoloBody([640,640],4,'s',pretrained=False).cuda().eval().requires_grad_(False);model.load_state_dict(state['model'],strict=True)
    head=KWayDiscriminator(2,input_channels=512).cuda().eval().requires_grad_(False);head.load_state_dict(state['discriminators'][0],strict=True)
    detection_loss=Loss(model);del state;gc.collect()
    def leaf(_m,_inputs,features):return (features[0].detach(),features[1].detach(),features[2].detach().requires_grad_(True))
    handle=model.backbone.register_forward_hook(leaf)
    paths=read(c/'image_index.json');sampled=read(cfg['fixed_cohort'])['sampled_image_indices'];meta=metadata();assert paths==read(run/'domain_cache/image_index.json')
    loader=DataLoader(Subset(SourceImages(paths),sampled),batch_size=12,shuffle=False,num_workers=2,generator=torch.Generator().manual_seed(11))
    rows=[];batches=[]
    for batch,(images,indices,widths,heights) in enumerate(loader):
        annotations=[]
        for owner,(index,width,height) in enumerate(zip(indices.tolist(),widths.tolist(),heights.tolist())):
            for x1,y1,x2,y2,category in json.loads(meta[paths[index]]['boxes_json']):
                x1,x2=np.clip([x1,x2],0,width)/width;y1,y2=np.clip([y1,y2],0,height)/height
                if x2>x1 and y2>y1:annotations.append([owner,category,(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1])
        labels=torch.tensor(annotations,device='cuda',dtype=torch.float32).reshape(-1,6)
        outputs=model(images.cuda());f=outputs[5];det=detection_loss(outputs[:5],labels)
        dg=torch.autograd.grad(det,f,retain_graph=True)[0].detach()
        target=torch.from_numpy(q[indices.numpy()]).cuda().detach();ce=-(target*head(GradientReverse.apply(f,coeff)).log_softmax(1)).sum(1).mean();weighted=config['adversarial_weight']*ce
        ag=torch.autograd.grad(weighted,f)[0].detach()
        fg=torch.zeros((len(images),1,*f.shape[-2:]),device='cuda',dtype=torch.bool);h,w=f.shape[-2:]
        for owner,_,cx,cy,bw,bh in labels.tolist():
            left=min(w-1,max(0,math.floor((cx-bw/2)*w)));top=min(h-1,max(0,math.floor((cy-bh/2)*h)))
            right=min(w,max(left+1,math.ceil((cx+bw/2)*w)));bottom=min(h,max(top+1,math.ceil((cy+bh/2)*h)))
            fg[int(owner),:,top:bottom,left:right]=True
        bg=~fg
        for owner,index in enumerate(indices.tolist()):
            total_a=float(ag[owner].square().sum());total_d=float(dg[owner].square().sum())
            for region,mask in [('full',torch.ones_like(fg[owner])),('foreground',fg[owner]),('background',bg[owner])]:
                a=ag[owner]*mask;b=dg[owner]*mask;stat=measures(a,b)
                rows.append(dict(anchor=args.anchor,batch=batch,image_index=index,region=region,area_fraction=float(mask.float().mean()),domain_energy_fraction=float(a.square().sum())/total_a if total_a else 0.,detection_energy_fraction=float(b.square().sum())/total_d if total_d else 0.,domain_to_full_detection_cosine=measures(a,dg[owner])['cosine'],**stat))
        batches.append(dict(batch=batch,image_indices=indices.tolist(),detection_loss=float(det),domain_ce=float(ce),full=measures(ag,dg),foreground=measures(ag*fg,dg*fg),background=measures(ag*bg,dg*bg),background_to_full_detection=measures(ag*bg,dg),foreground_area=float(fg.float().mean())))
        print('REGIONAL_BATCH',args.anchor,batch,flush=True)
        del outputs,f,det,dg,target,ce,weighted,ag
    handle.remove();assert len(batches)==8
    csv_write(out/'per_image_gradients.csv',rows);write(out/'per_batch_gradients.json',batches)
    np.save(out/'sampled_soft_targets.npy',q[sampled]);write(out/'source_batches.json',dict(image_indices=sampled,paths=[paths[i] for i in sampled]))
    write(out/'completion.json',dict(complete=True,anchor=args.anchor,checkpoint=str(path),source_snapshot=cfg['source_snapshot'],images=96,batches=8,global_step=step,grl_coeff=coeff,adversarial_weight=config['adversarial_weight'],optimizer_updates=0,source_only=True,unseen_used=False,mode='paired Student/image head eval; fixed source cohort; no augmentation; feature-leaf gradients',torch=torch.__version__,numpy=np.__version__,gpu=os.environ['CUDA_VISIBLE_DEVICES'],limitations='instantaneous feature-space projection, not parameter-gradient or historical augmented training causality'))
    print('REGIONAL_COMPLETE',args.anchor,flush=True)


if __name__=='__main__':main()
