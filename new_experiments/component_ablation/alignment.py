"""Mutually exclusive object-level FAB and supervised contrastive alignment."""
import torch
from torch.nn import functional as F

from utils.comparison_training import domain_triplet, pooled_objects


def supcon_loss(features, labels, temperature=0.07, eps=1e-8):
    """Same-class positives over all non-self objects, matching SupConLoss_feats."""
    if temperature <= 0:
        raise ValueError('SupCon temperature must be positive')
    if len(features) < 2:
        return features.sum() * 0.0
    feats = F.normalize(features, dim=1)
    labels = labels.reshape(-1).to(feats.device)
    sim = feats @ feats.t() / temperature
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    self_mask = torch.eye(len(feats), device=feats.device, dtype=torch.bool)
    positive = labels[:, None].eq(labels[None, :]) & ~self_mask
    log_prob = sim - (sim.exp().masked_fill(self_mask, 0.0).sum(1, keepdim=True) + eps).log()
    counts = positive.sum(1)
    valid = counts > 0
    if not valid.any():
        return feats.sum() * 0.0
    return -((positive * log_prob).sum(1)[valid] / counts[valid]).mean()


def content_alignment(outputs, targets, domains, count, align_type, temperature=0.07):
    """Pool J02 GT boxes on feat3 and feat2 and average the two scale losses."""
    if align_type == 'triplet':
        return domain_triplet(outputs, targets, domains, count)
    if align_type == 'none' or not len(targets):
        return (outputs[5].sum() + outputs[6].sum()) * 0.0, 0
    if align_type != 'supcon':
        raise ValueError(f'Unsupported alignment: {align_type}')
    labels = targets[:, 1].long()
    positives = labels[:, None].eq(labels[None, :])
    positives.fill_diagonal_(False)
    anchors = int(positives.any(1).sum())
    losses = [supcon_loss(pooled_objects(feature, targets), labels, temperature)
              for feature in (outputs[5], outputs[6])]
    return torch.stack(losses).mean(), anchors * len(losses)
