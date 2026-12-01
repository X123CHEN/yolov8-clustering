"""Paired source image-domain head adaptation with the Student held fixed."""
import argparse,gc,os,sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from common import ROOT,read,write,csv_write


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--anchor',choices=['refresh025_after','selected028'],required=True);args=parser.parse_args()
    cfg=read(ROOT/'diagnosis_config.json');c=Path(cfg['source_batch']);run=c/'C08_online_background_style';out=ROOT/args.anchor
    assert not (out/'completion.json').exists();out.mkdir(exist_ok=True)
    assert int(os.environ['CUDA_VISIBLE_DEVICES']) in [0,1,4,5]
    torch.set_num_threads(2);torch.manual_seed(11);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    sys.path.insert(0,cfg['source_snapshot']);sys.path.append(str(c))
    from nets.yolo import YoloBody
    from new_experiments.component_ablation.discriminator import KWayDiscriminator
    from extract_roi import SourceImages
    split=read(cfg['source_split']);rng=np.random.default_rng(11)
    train=rng.choice(split['train'],size=cfg['train_images'],replace=False);test=rng.choice(split['test'],size=cfg['test_images'],replace=False);ids=np.r_[train,test]
    assert len(np.unique(ids))==len(ids)
    paths=read(c/'image_index.json');path=run/('refresh_snapshots/epoch_025_after.pt' if args.anchor=='refresh025_after' else 'best_training_state.pt')
    state=torch.load(path,map_location='cpu');q=np.asarray(state['latent_domain']['soft'])[ids].astype(np.float32).copy();weight=state['config']['adversarial_weight']
    model=YoloBody([640,640],4,'s',pretrained=False).cuda().eval().requires_grad_(False);model.load_state_dict(state['model'],strict=True)
    head=KWayDiscriminator(2,input_channels=512).cuda();head.load_state_dict(state['discriminators'][0],strict=True)
    optimizer=torch.optim.Adam(head.parameters(),lr=state['config']['critic_lr'],betas=(.9,.999));optimizer.load_state_dict(state['critic_optimizers'][0]);del state;gc.collect()
    features=np.lib.format.open_memmap(out/'source_feat3.npy',mode='w+',dtype=np.float32,shape=(len(ids),512,20,20))
    loader=DataLoader(Subset(SourceImages(paths),ids.tolist()),batch_size=12,shuffle=False,num_workers=2,generator=torch.Generator().manual_seed(11))
    offset=0
    with torch.inference_mode():
        for images,indices,widths,heights in loader:
            images=images.cuda();f=model.backbone(images)[2]
            if offset==0:
                original=model(images)[5];assert torch.allclose(f,original,atol=1e-6,rtol=1e-5)
            features[offset:offset+len(images)]=f.cpu().numpy();offset+=len(images)
    features.flush();del model;gc.collect();torch.cuda.empty_cache()
    target=torch.from_numpy(q).cuda();cut=len(train)
    def prediction():
        head.eval();values=[]
        with torch.inference_mode():
            for first in range(cut,len(ids),12):
                x=torch.from_numpy(np.array(features[first:first+12])).cuda();logp=head(x).log_softmax(1)
                values.extend((-(target[first:first+12]*logp).sum(1)).cpu().tolist())
        return np.array(values)
    before=prediction();prior=q[:cut].mean(0).astype(np.float64);prior_ce=-(q[cut:]*np.log(np.maximum(prior,1e-12))).sum(1)
    curve=[]
    for epoch in range(20):
        head.train();order=np.random.default_rng(11+epoch).permutation(cut);loss_sum=0
        for first in range(0,cut,12):
            index=order[first:first+12];x=torch.from_numpy(np.array(features[index])).cuda();optimizer.zero_grad(set_to_none=True)
            loss=-(target[index]*head(x).log_softmax(1)).sum(1).mean();(weight*loss).backward();optimizer.step();loss_sum+=float(loss)*len(index)
        curve.append(dict(epoch=epoch+1,source_train_ce=loss_sum/cut))
        if (epoch+1)%5==0:print('IMAGE_HEAD_ADAPT',args.anchor,epoch+1,loss_sum/cut,flush=True)
    after=prediction();delta=after-before;dp=after-prior_ce;bootstrap=np.random.default_rng(11).integers(0,len(test),size=(200,len(test)))
    ci=np.quantile(delta[bootstrap].mean(1),[.025,.975]).tolist();pci=np.quantile(dp[bootstrap].mean(1),[.025,.975]).tolist()
    csv_write(out/'training.csv',curve);csv_write(out/'test_per_image.csv',[dict(image_index=int(i),original_ce=float(a),adapted_ce=float(b),prior_ce=float(p)) for i,a,b,p in zip(test,before,after,prior_ce)])
    np.save(out/'actual_soft_targets.npy',q);write(out/'source_cohort.json',dict(train=train.tolist(),test=test.tolist(),all=ids.tolist()))
    torch.save(dict(head=head.state_dict(),optimizer=optimizer.state_dict()),out/'adapted_head.pt')
    result=dict(complete=True,anchor=args.anchor,checkpoint=str(path),source_snapshot=cfg['source_snapshot'],source_only=True,student_updates=0,head_updates=20*int(np.ceil(cut/12)),head_epochs=20,train_images=cut,test_images=len(test),original_test_ce=float(before.mean()),adapted_test_ce=float(after.mean()),prior_test_ce=float(prior_ce.mean()),adapted_minus_original_ci=ci,adapted_minus_prior_ci=pci,supports_adaptation_headroom=ci[1]<0 and pci[1]<0,lr=optimizer.param_groups[0]['lr'],adversarial_weight=weight,paired_optimizer_resumed=True,feature_matches_complete_forward=True,unseen_used=False,torch=torch.__version__,numpy=np.__version__,gpu=os.environ['CUDA_VISIBLE_DEVICES'],limitation='fixed source eval features, limited cohort, descriptive bootstrap; not detection-training benefit')
    write(out/'completion.json',result);print('IMAGE_HEAD_ADAPT_COMPLETE',result,flush=True)


if __name__=='__main__':main()
