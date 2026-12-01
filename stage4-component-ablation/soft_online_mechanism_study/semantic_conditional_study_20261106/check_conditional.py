"""Check the actual conditional objective's gradients and reduction."""
import sys

import torch
from torch.nn import functional as F

from common import ROOT, write

sys.path.insert(0,str(ROOT/'model_validation/source_snapshot'))
from new_experiments.component_ablation.class_conditional import ConditionalROIDiscriminator, conditional_roi_loss
from utils.comparison_training import pooled_objects


def main():
    torch.manual_seed(11)
    head=ConditionalROIDiscriminator()
    f=torch.randn(2,512,8,8,requires_grad=True)
    target=torch.tensor([[0.,0.,.25,.25,.3,.3],[0.,1.,.7,.7,.2,.2],[1.,3.,.5,.5,.4,.4]])
    q=torch.tensor([[.7,.3],[.2,.8]],requires_grad=True)
    loss,stats=conditional_roi_loss(head,f,target,q,1.)
    g=torch.autograd.grad(loss,f,retain_graph=True)[0]
    gq=torch.autograd.grad(loss,q,allow_unused=True)[0]
    assert gq is None
    unreversed,_=conditional_roi_loss(head,f,target,q,-1.)
    gu=torch.autograd.grad(unreversed,f)[0]
    assert torch.equal(g,-gu)
    emb=pooled_objects(f,target)
    logits=head(emb,target[:,1].long(),0.)
    ce=-(q.detach()[target[:,0].long()]*F.log_softmax(logits,1)).sum(1)
    manual=((ce[0]+ce[1])/2+ce[2])/2
    assert torch.allclose(loss,manual,atol=1e-7)
    sample=emb[:1].detach().repeat(2,1)
    assert not torch.equal(head(sample,torch.tensor([0,1]),0.)[0],head(sample,torch.tensor([0,1]),0.)[1])
    empty,_=conditional_roi_loss(head,f,target[:0],q,1.)
    assert empty.item()==0 and torch.autograd.grad(empty,f)[0].abs().max().item()==0
    write(ROOT/'model_validation/objective_verification.json',dict(passed=True,
        target_detached=True,grl_exact_sign_reversal=True,per_image_reduction=True,
        explicit_class_condition=True,empty_roi_zero_gradient=True,head_parameters=sum(p.numel() for p in head.parameters())))
    print('Conditional objective verified:',stats)


if __name__=='__main__':main()
