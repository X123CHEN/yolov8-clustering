"""One detached image-domain head step with its running buffers preserved."""
import torch


def detached_image_head_step(head, optimizer, feature, soft_target, weight):
    buffers={name:value.detach().clone() for name,value in head.named_buffers()}
    optimizer.zero_grad(set_to_none=True)
    logits=head(feature.detach())
    ce=-(soft_target.detach()*logits.log_softmax(1)).sum(1).mean()
    (weight*ce).backward()
    optimizer.step()
    with torch.no_grad():
        for name,value in head.named_buffers():value.copy_(buffers[name])
    optimizer.zero_grad(set_to_none=True)
    return float(ce.detach())
