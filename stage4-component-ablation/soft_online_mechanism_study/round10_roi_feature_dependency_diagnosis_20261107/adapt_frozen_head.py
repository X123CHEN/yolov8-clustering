"""Fixed twenty-epoch source-only adaptation of paired heads on frozen Student ROIs."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from common import ROOT,read,write,csv_write
from analyze_dependency import mean_image,interval,predict,ce


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--anchor',required=True)
    args=parser.parse_args();config=read(ROOT/'diagnosis_config.json');rule=config['head_tracking_diagnostic']
    folder=ROOT/args.anchor;out=folder/'head_tracking';assert not (out/'completion.json').exists();out.mkdir(exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(11)
    sys.path.insert(0,config['source_snapshot'])
    from new_experiments.component_ablation.class_conditional import ConditionalROIDiscriminator
    head=ConditionalROIDiscriminator()
    state=torch.load(config['anchors'][args.anchor],map_location='cpu')
    head.load_state_dict(state['conditional_head'],strict=True)
    optimizer=torch.optim.Adam(head.parameters(),lr=rule['lr'],betas=(.9,.999))
    optimizer.load_state_dict(state['conditional_optimizer']);assert optimizer.param_groups[0]['lr']==rule['lr']
    del state
    index=read(folder/'roi_index.json');owners=np.asarray([r['image_index'] for r in index]);classes=np.asarray([r['category'] for r in index],dtype=np.int64)
    counts=np.bincount(owners,minlength=12742);features=np.load(folder/'roi_feat3.npy')
    q=np.load(folder/'actual_soft_targets.npy');split=read(ROOT/'image_split.json')
    train=np.asarray(split['train']);test=np.asarray(split['test']);test_ids=np.where(np.isin(owners,test))[0]
    # ROIs are sorted by source image, preserving all instances for each sampled image.
    starts=np.r_[0,np.cumsum(counts)]
    original=predict(head,features[test_ids],classes[test_ids]);test_q=q[owners[test_ids]].astype(np.float64)
    baseline=mean_image(ce(test_q,original),owners[test_ids],counts,test)
    train_rows=[];updates=0
    for epoch in range(rule['epochs']):
        order=np.random.default_rng(config['seed']+epoch).permutation(train)
        loss_sum=0.;images_seen=0
        for first in range(0,len(order),rule['batch_images']):
            images=order[first:first+rule['batch_images']]
            ids=np.concatenate([np.arange(starts[i],starts[i+1]) for i in images])
            optimizer.zero_grad(set_to_none=True)
            logits=head(torch.from_numpy(features[ids]),torch.from_numpy(classes[ids]),0.)
            values=-(torch.from_numpy(q[owners[ids]])*logits.log_softmax(1)).sum(1)
            loss=(values/torch.from_numpy(counts[owners[ids]]).to(values.dtype)).sum()/len(images)
            assert torch.isfinite(loss)
            (rule['loss_weight']*loss).backward();optimizer.step();updates+=1
            loss_sum+=float(loss.detach())*len(images);images_seen+=len(images)
        train_rows.append(dict(epoch=epoch+1,source_train_ce=loss_sum/images_seen,head_updates=updates))
        if (epoch+1)%5==0:print('FROZEN_HEAD_ADAPT',args.anchor,epoch+1,loss_sum/images_seen,flush=True)
    final=predict(head,features[test_ids],classes[test_ids])
    final_ce=mean_image(ce(test_q,final),owners[test_ids],counts,test)
    target='initial_q0' if args.anchor=='refresh025_before' else 'first_refresh_q25'
    class_prior=np.asarray(read(ROOT/'fitted_priors.json')['priors'][target]['class_prior'])
    prior_ce=mean_image(ce(test_q,class_prior[classes[test_ids]]),owners[test_ids],counts,test)
    rng=np.random.default_rng(config['seed']);bootstrap=rng.integers(0,len(test),size=(config['bootstrap_repeats'],len(test)))
    delta_old=final_ce-baseline;delta_prior=final_ce-prior_ce
    with np.load(ROOT/'permutation_indices.npz') as permutations:
        indices=permutations['within_class'];assert np.array_equal(permutations['test_roi_indices'],test_ids)
        shuffled=np.stack([mean_image(ce(test_q,predict(head,features[test_ids[p]],classes[test_ids])),owners[test_ids],counts,test) for p in indices])
    shuffle_delta=shuffled.mean(0)-final_ce
    old_ci=interval(delta_old,bootstrap);prior_ci=interval(delta_prior,bootstrap);shuffle_ci=interval(shuffle_delta,bootstrap)
    csv_write(out/'training.csv',train_rows)
    csv_write(out/'test_per_image.csv',[dict(image_index=int(i),original_ce=float(baseline[j]),adapted_ce=float(final_ce[j]),class_prior_ce=float(prior_ce[j]),within_class_shuffled_ce=float(shuffled[:,j].mean())) for j,i in enumerate(test)])
    torch.save(dict(head=head.state_dict(),optimizer=optimizer.state_dict()),out/'adapted_head.pt')
    summary=dict(complete=True,anchor=args.anchor,source_only=True,student_updates=0,head_only=True,
        head_epochs=rule['epochs'],head_updates=updates,source_train_images=len(train),source_test_images=len(test),
        original_test_ce=float(baseline.mean()),adapted_test_ce=float(final_ce.mean()),class_prior_test_ce=float(prior_ce.mean()),
        adapted_minus_original=float(delta_old.mean()),adapted_minus_original_ci=old_ci,
        adapted_minus_class_prior=float(delta_prior.mean()),adapted_minus_class_prior_ci=prior_ci,
        adapted_within_class_shuffle_ce_delta=float(shuffle_delta.mean()),adapted_within_class_shuffle_ce_delta_ci=shuffle_ci,
        supports_adaptation_headroom=old_ci[1]<0 and prior_ci[1]<0,unseen_used=False,detection_ap_read=False,
        original_paired_checkpoint=config['anchors'][args.anchor],optimizer_state_resumed=True,
        limitation='fixed eval/no-augmentation features; source head adaptation, not a detection-training outcome')
    write(out/'completion.json',summary);print('FROZEN_HEAD_ADAPT_COMPLETE',summary,flush=True)


if __name__=='__main__':main()
