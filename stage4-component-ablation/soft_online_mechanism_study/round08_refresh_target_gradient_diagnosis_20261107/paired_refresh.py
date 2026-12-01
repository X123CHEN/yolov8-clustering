"""One saved refresh-boundary model/forward, before versus after source targets."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader,Subset

from common import ROOT,read,write,csv_write,metadata

STUDY=ROOT.parent/'semantic_conditional_study_20261106'
RUN=STUDY/'model_validation/C01_online_class_conditional'


def cosine(a,b):
    norm=float(a.norm()*b.norm())
    return float((a*b).sum()/norm) if norm else None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh',type=int,choices=[25,35],required=True)
    args=parser.parse_args()
    output=ROOT/f'refresh_{args.refresh:03d}'
    assert not (output/'completion.json').exists(),'Keep completed outputs.'
    assert int(os.environ['CUDA_VISIBLE_DEVICES']) in read(STUDY/'autonomous_execution_policy.json')['allowed_gpus']
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert read(STUDY/'model_validation/final_verification.json')['passed']
    torch.set_num_threads(2);torch.manual_seed(11)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    snapshot=STUDY/'model_validation/source_snapshot'
    sys.path.insert(0,str(snapshot))
    sys.path.append(str(STUDY))
    from extract_roi import SourceImages
    from nets.yolo import YoloBody
    from nets.yolo_training import Loss
    from utils.comparison_training import pooled_objects
    from new_experiments.component_ablation.discriminator import KWayDiscriminator,GradientReverse,dann_coefficient
    from new_experiments.component_ablation.class_conditional import ConditionalROIDiscriminator
    before_path=RUN/'refresh_snapshots'/f'epoch_{args.refresh:03d}_before.pt'
    after_path=RUN/'refresh_snapshots'/f'epoch_{args.refresh:03d}_after.pt'
    before=torch.load(before_path,map_location='cpu');after=torch.load(after_path,map_location='cpu')
    for group in ['model','conditional_head']:
        assert all(torch.equal(before[group][key],after[group][key]) for key in before[group])
    assert all(torch.equal(before['discriminators'][0][key],after['discriminators'][0][key]) for key in before['discriminators'][0])
    targets_by_version={'before':np.asarray(before['latent_domain']['soft']).copy(),
                        'after':np.asarray(after['latent_domain']['soft']).copy()}
    assert before['latent_domain']['last_refresh_epoch']<args.refresh==after['latent_domain']['last_refresh_epoch']
    config=before['config'];coefficient=dann_coefficient(before['global_step'],config['epochs']*config['steps_per_epoch'])
    model=YoloBody([640,640],4,'s',pretrained=False).cuda().eval().requires_grad_(False)
    model.load_state_dict(before['model'],strict=True)
    image_head=KWayDiscriminator(2,input_channels=512).cuda().eval().requires_grad_(False)
    image_head.load_state_dict(before['discriminators'][0],strict=True)
    roi_head=ConditionalROIDiscriminator().cuda().eval().requires_grad_(False)
    roi_head.load_state_dict(before['conditional_head'],strict=True)
    detector_loss=Loss(model)
    del before,after;gc.collect()
    paths=read(STUDY/'image_index.json');sampled=read(STUDY/'model_validation/weight_calibration.json')['sampled_image_indices']
    assert paths==read(RUN/'domain_cache/image_index.json')
    meta=metadata()
    loader=DataLoader(Subset(SourceImages(paths),sampled),batch_size=12,shuffle=False,num_workers=2,
                      generator=torch.Generator().manual_seed(11))
    def feature_leaf(_module,_inputs,features):
        return (features[0].detach(),features[1].detach(),features[2].detach().requires_grad_(True))
    leaf_handle=model.backbone.register_forward_hook(feature_leaf)
    rows=[];batch_metadata=[]
    for batch,(images,indices,widths,heights) in enumerate(loader):
        annotations=[]
        for owner,(index,width,height) in enumerate(zip(indices.tolist(),widths.tolist(),heights.tolist())):
            for x1,y1,x2,y2,category in json.loads(meta[paths[index]]['boxes_json']):
                x1,x2=np.clip([x1,x2],0,width)/width;y1,y2=np.clip([y1,y2],0,height)/height
                if x2>x1 and y2>y1:
                    annotations.append([owner,category,(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1])
        labels=torch.tensor(annotations,device='cuda',dtype=torch.float32).reshape(-1,6)
        assert len(labels)>0
        if batch==0:
            small_labels=labels[labels[:,0]<2]
            leaf_handle.remove()
            full_outputs=model(images[:2].cuda().requires_grad_(True))
            full_detection=detector_loss(full_outputs[:5],small_labels)
            full_gradient=torch.autograd.grad(full_detection,full_outputs[5])[0].detach().cpu()
            full_feature=full_outputs[5].detach().cpu()
            del full_outputs,full_detection
            leaf_handle=model.backbone.register_forward_hook(feature_leaf)
            leaf_outputs=model(images[:2].cuda())
            leaf_detection=detector_loss(leaf_outputs[:5],small_labels)
            leaf_gradient=torch.autograd.grad(leaf_detection,leaf_outputs[5])[0].detach().cpu()
            assert torch.allclose(full_feature,leaf_outputs[5].detach().cpu(),atol=1e-6,rtol=1e-5)
            assert torch.allclose(full_gradient,leaf_gradient,atol=1e-6,rtol=1e-5)
            write(output/'feature_leaf_verification.json',dict(passed=True,source_images=2,
                feature_values_match_full_graph=True,detection_feature_gradient_matches_full_graph=True))
            del leaf_outputs,leaf_detection,full_feature,full_gradient,leaf_gradient
        outputs=model(images.cuda());feature=outputs[5]
        detection=detector_loss(outputs[:5],labels)
        detection_gradient=torch.autograd.grad(detection,feature,retain_graph=True)[0].detach()
        image_logp=image_head(GradientReverse.apply(feature,coefficient)).log_softmax(1)
        roi_logp=roi_head(pooled_objects(feature,labels),labels[:,1].long(),coefficient).log_softmax(1)
        owners=labels[:,0].long();counts=torch.bincount(owners,minlength=len(images)).to(feature.dtype)
        gradients={}
        for version,full_q in targets_by_version.items():
            q=torch.from_numpy(full_q[indices.numpy()]).cuda().detach()
            image_ce=-(q*image_logp).sum(1).mean()
            roi_ce=(-(q[owners]*roi_logp).sum(1)/counts[owners]).sum()/len(images)
            losses={'image_domain':config['adversarial_weight']*image_ce,
                    'conditional_roi':config['conditional_adversarial_weight']*roi_ce}
            losses['combined_domain']=sum(losses.values())
            gradients[version]={}
            for component,value in losses.items():
                gradient=torch.autograd.grad(value,feature,retain_graph=True)[0].detach()
                assert torch.isfinite(gradient).all() and torch.isfinite(value)
                gradients[version][component]=gradient
                rows.append(dict(batch=batch,version=version,component=component,weighted_ce=float(value),
                    weighted_gradient_norm=float(gradient.norm()),detection_gradient_norm=float(detection_gradient.norm()),
                    domain_detection_norm_ratio=float(gradient.norm()/detection_gradient.norm()),
                    domain_detection_cosine=cosine(gradient,detection_gradient),
                    before_after_gradient_cosine=cosine(gradients['before'][component],gradient) if version=='after' else 1.,
                    images=len(images),rois=len(labels)))
            assert torch.allclose(gradients[version]['combined_domain'],
                gradients[version]['image_domain']+gradients[version]['conditional_roi'],atol=1e-8,rtol=1e-5)
        a=targets_by_version['before'][indices.numpy()];b=targets_by_version['after'][indices.numpy()];middle=(a+b)/2
        js=float((.5*((a*np.log(np.maximum(a,1e-12)/np.maximum(middle,1e-12))).sum(1)
                      +(b*np.log(np.maximum(b,1e-12)/np.maximum(middle,1e-12))).sum(1))).mean())
        batch_metadata.append(dict(batch=batch,image_indices=indices.tolist(),rois=len(labels),
            class_counts=torch.bincount(labels[:,1].long(),minlength=4).cpu().tolist(),
            detection_loss=float(detection),target_js_nats=js))
        print('PAIRED_REFRESH_BATCH',args.refresh,batch,flush=True)
        del outputs,feature,detection,detection_gradient,image_logp,roi_logp,image_ce,roi_ce,losses,value,gradients,gradient
    assert len(batch_metadata)==8
    csv_write(output/'paired_gradients.csv',rows)
    write(output/'source_batches.json',batch_metadata)
    write(output/'completion.json',dict(complete=True,refresh_epoch=args.refresh,images=96,batches=8,seed=11,
        before_checkpoint=str(before_path),after_checkpoint=str(after_path),source_snapshot=str(snapshot),
        source_only=True,optimizer_updates=0,model_and_heads_identical_across_targets=True,
        logits_shared=True,gradient_linearity_verified=True,grl_coefficient=coefficient,
        feature_leaf_verified_against_full_input_graph=True,
        mode='saved Student/image/ROI heads in eval; no augmentation; one forward per batch',
        preprocessing='RGB BICUBIC direct640 /255; original GT ROI mean pooling',
        sampled_image_indices=sampled,unseen_used=False,training_changed=False,
        limitation='instantaneous target counterfactual; not training feedback or actual augmented minibatch gradients',
        torch=torch.__version__,numpy=np.__version__,gpu=os.environ['CUDA_VISIBLE_DEVICES']))
    print('PAIRED_REFRESH_COMPLETE',args.refresh,flush=True)


if __name__=='__main__':main()
