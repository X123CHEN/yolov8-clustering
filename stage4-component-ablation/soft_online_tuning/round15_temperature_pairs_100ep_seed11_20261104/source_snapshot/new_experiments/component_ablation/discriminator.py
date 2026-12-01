"""S4 convolutional K-way head and hard-label gradient reversal objective."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from nets.maddg import Discriminator1


class KWayDiscriminator(Discriminator1):
    def __init__(self, count, input_channels=512):
        super().__init__(input_channels=input_channels)
        self.model[-1] = nn.Conv2d(512, count, 4, 1, 1, bias=False)

    def forward(self, features):
        return super().forward(features).mean((2, 3))


class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, feature, coefficient):
        ctx.coefficient = float(coefficient)
        return feature.view_as(feature)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.coefficient * gradient, None


def dann_coefficient(step, total_steps):
    progress = min(1., max(0., step / max(total_steps, 1)))
    return 2. / (1. + math.exp(-10. * progress)) - 1.


def hard_domain_loss(discriminator, feature, domains, coefficient):
    logits = discriminator(GradientReverse.apply(feature, coefficient))
    return F.cross_entropy(logits, domains), logits


def confusion_counts(logits, domains):
    k = logits.shape[1]
    return torch.bincount(domains * k + logits.argmax(1), minlength=k * k).reshape(k, k)
