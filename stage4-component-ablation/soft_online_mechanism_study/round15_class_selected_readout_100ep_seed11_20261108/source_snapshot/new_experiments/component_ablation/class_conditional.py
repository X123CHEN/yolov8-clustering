"""Shared ROI trunk with GT-class-selected domain readouts."""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F

from utils.comparison_training import pooled_objects
from new_experiments.component_ablation.discriminator import GradientReverse


class ConditionalROIDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(516,128),nn.LeakyReLU(.2),nn.Linear(128,2))
        for module in self.modules():
            if isinstance(module,nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)
        original_output=self.net[2]
        self.readouts=nn.ModuleList([deepcopy(original_output) for _ in range(4)])
        self.net=self.net[:2]

    def forward(self,features,classes,coefficient):
        condition=features.new_zeros((len(features),4))
        hidden=self.net(torch.cat([GradientReverse.apply(features,coefficient),condition],1))
        logits=torch.stack([readout(hidden) for readout in self.readouts],dim=1)
        return logits[torch.arange(len(features),device=features.device),classes.long().detach()]


def conditional_roi_loss(head,feature,targets,image_soft_targets,coefficient):
    if not len(targets):
        return feature.sum()*0,dict(rois=0,class_counts=[0]*4)
    embedding=pooled_objects(feature,targets)
    owners=targets[:,0].long()
    classes=targets[:,1].long()
    logits=head(embedding,classes,coefficient)
    per_roi=-(image_soft_targets.detach()[owners]*F.log_softmax(logits,1)).sum(1)
    counts=torch.bincount(owners,minlength=len(feature)).to(per_roi.dtype)
    loss=(per_roi/counts[owners]).sum()/len(feature)
    return loss,dict(rois=len(targets),class_counts=torch.bincount(classes,minlength=4).detach().cpu().tolist())


@torch.no_grad()
def mined_records(feature,targets,image_domains):
    """Actual per-forward K=2 pools and batch-hard indices, without gradients."""
    if not len(targets): return []
    embedding=pooled_objects(feature,targets)
    labels=targets[:,1].long();domains=image_domains[targets[:,0].long()]
    distance=(embedding.square().sum(1)[:,None]+embedding.square().sum(1)[None,:]
        -2*embedding@embedding.t()).clamp_min(1e-12).sqrt()
    groups=[]
    if (domains==0).any() and (domains==1).any():
        groups.append(('inter_all',torch.ones_like(domains,dtype=torch.bool)))
    groups += [(f'intra_{k}',domains==k) for k in range(2)]
    rows=[]
    for name,mask in groups:
        ids=torch.where(mask)[0]
        if len(ids)<3: continue
        lab=labels[ids]
        same=lab[:,None]==lab[None,:]
        pos=same & ~torch.eye(len(ids),device=ids.device,dtype=torch.bool)
        neg=~same;valid=pos.any(1)&neg.any(1)
        local=distance[ids][:,ids]
        p=local.masked_fill(~pos,-torch.inf).argmax(1)
        n=local.masked_fill(~neg,torch.inf).argmin(1)
        for a in torch.where(valid)[0].tolist():
            rows.append(dict(pool=name,anchor=int(ids[a]),positive=int(ids[p[a]]),negative=int(ids[n[a]])))
    return rows
