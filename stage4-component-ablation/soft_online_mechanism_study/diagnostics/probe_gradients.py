"""Probe detection/domain gradients at three backbone layers of the final saved student."""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',required=True)
    parser.add_argument('--batches',type=int,default=64)
    args = parser.parse_args()
    folder = Path(json.loads((ROOT/'experiment_paths.json').read_text())[args.experiment])
    snapshot = folder.parent/'source_snapshot'
    sys.path.insert(0,str(snapshot))
    from new_experiments.component_ablation.bootstrap import setup
    setup(snapshot)
    from utils.comparison_training import prepare_data
    from new_experiments.component_ablation.latent_domain import IndexedDomainDataset,indexed_domain_collate,soft_domain_loss
    from new_experiments.component_ablation.discriminator import KWayDiscriminator,dann_coefficient
    from nets.yolo import YoloBody
    from nets.yolo_training import Loss

    assert torch.cuda.device_count()==1
    torch.set_num_threads(2)
    torch.manual_seed(11);np.random.seed(11);random.seed(11)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    state=torch.load(folder/'training_state.pt',map_location='cpu')
    assert state['epoch']==100
    config=state['config']
    names,_,_,rows,records,owners,_,_=prepare_data('latent_unique')
    paths=sorted(records)
    assert paths==json.loads((folder/'domain_cache/image_index.json').read_text())
    dataset=IndexedDomainDataset(rows,records,owners,4,100)
    dataset.base.epoch_now=99
    loader=DataLoader(dataset,batch_size=12,shuffle=True,num_workers=0,
                      generator=torch.Generator().manual_seed(11),collate_fn=indexed_domain_collate)
    model=YoloBody([640,640],4,'s',pretrained=False).cuda().train()
    model.load_state_dict(state['model'],strict=True)
    discriminator=KWayDiscriminator(2,input_channels=512).cuda().train()
    discriminator.load_state_dict(state['discriminators'][0],strict=True)
    loss_fn=Loss(model)
    targets=state['latent_domain']['soft']
    hard=state['latent_domain']['hard']
    coefficient=dann_coefficient(state['global_step'],100*len(loader))
    weight=config['adversarial_weight']
    rows_out,contributions,sampled=[],[],[]
    for step,(images,boxes,_,indices) in enumerate(itertools.islice(loader,args.batches)):
        outputs=model(images.cuda())
        q=torch.from_numpy(targets[indices.numpy()]).cuda()
        detection=loss_fn(outputs[:5],boxes.cuda())*config['detection_weight']
        domain,logits=soft_domain_loss(discriminator,outputs[5],q,coefficient)
        domain=domain*weight
        features=[outputs[7],outputs[6],outputs[5]]
        gd=torch.autograd.grad(detection,features,retain_graph=True)
        ga=torch.autograd.grad(domain,features)
        for layer,a,b in zip(['feat1_80x80','feat2_40x40','feat3_20x20'],gd,ga):
            na,nb=float(a.norm()),float(b.norm())
            rows_out.append(dict(experiment=args.experiment,checkpoint_epoch=100,batch=step,layer=layer,
                detection_norm=na,domain_norm=nb,ratio=nb/max(na,1e-30),
                cosine=float((a*b).sum())/max(na*nb,1e-30),detection_loss=float(detection),domain_loss=float(domain)))
        with torch.no_grad():
            per=-(q*logits.log_softmax(1)).sum(1)
            for i,idx in enumerate(indices.tolist()):
                sampled.append(paths[idx])
                contributions.append(dict(experiment=args.experiment,batch=step,image=paths[idx],
                    hard=int(hard[idx]),domain_ce=float(per[i]),q0=float(q[i,0]),q1=float(q[i,1]),
                    predicted0=float(logits.softmax(1)[i,0])))
        if step%16==0: print(args.experiment,'gradient_batches',step+1,args.batches,flush=True)
        del outputs,features,gd,ga,a,b,detection,domain,logits,q,per
    out=ROOT/'results/gradient_probes'/args.experiment
    out.mkdir(parents=True,exist_ok=True)
    for filename,rows in [('layer_gradients.csv',rows_out),('sample_contributions.csv',contributions)]:
        with (out/filename).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'completion.json').write_text(json.dumps(dict(experiment=args.experiment,checkpoint=str(folder/'training_state.pt'),
        epoch=100,batches=args.batches,samples=len(sampled),seed=11,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
        grl_coefficient=coefficient,domain_weight=weight,source_snapshot=str(snapshot),
        mode='train-mode forward/backward probes; no optimizer updates; in-memory BatchNorm only',
        limitation='Final student and matching discriminator only; cannot explain selected early EMA checkpoint gradients.',
        fab='not evaluated or modified'),indent=2)+'\n')
    print('COMPLETE',args.experiment,flush=True)


if __name__=='__main__':
    main()
