"""Support Reliability Weighting (SRW): quality statistics and adaptive bias fusion."""
import torch
from torch import nn
from torch.nn import functional as F

QUALITY_FEATURES = (
    'foreground_directional_compactness',
    'low_background_directional_compactness',
    'high_background_directional_compactness',
    'foreground_low_background_cosine',
    'foreground_high_background_cosine',
    'query_mean_foreground_cosine',
    'query_mean_low_background_cosine',
    'query_mean_high_background_cosine',
    'query_margin_mean_div2',
    'query_margin_second_moment_div4',
)


def quality_statistics(query_feature, support_feature, prototypes, margin):
    """Ten bounded, spatial-order-invariant scalars; no region size/count input.

    The statistics are deliberately detached. The gate can learn how to weight
    evidence, while encoder gradients still follow the original margin pathway.
    This avoids adding a second optimization incentive to inflate quality scores.
    """
    with torch.no_grad():
        support_unit = F.normalize(support_feature.detach(), dim=1)
        foreground = F.normalize(prototypes['foreground'].detach(), dim=1)
        query_mean = F.normalize(query_feature.detach().mean((2, 3, 4)), dim=1)
        zero = query_mean.new_zeros(())

        def compactness(prototype, weight):
            direction = F.normalize(prototype.detach(), dim=1)
            cosine = (support_unit * direction[:, :, None, None, None]).sum(1, keepdim=True)
            return (cosine * weight).sum() / weight.sum().clamp_min(1e-8)

        compact = [compactness(prototypes['foreground'], prototypes['foreground_weight'])]
        separation, query_background = [], []
        for slot in prototypes['background_slots']:
            if slot is None:
                compact.append(zero)
                separation.append(zero)
                query_background.append(zero)
            else:
                prototype, weight = slot
                direction = F.normalize(prototype.detach(), dim=1)
                compact.append(compactness(prototype, weight))
                separation.append((foreground * direction).sum())
                query_background.append((query_mean * direction).sum())
        m = margin.detach()
        values = compact + separation + [(query_mean * foreground).sum()] + query_background
        values += [m.mean() / 2, m.square().mean() / 4]
        result = torch.stack(values)
        if result.shape != (len(QUALITY_FEATURES),) or not torch.isfinite(result).all():
            raise RuntimeError('Nonfinite or mis-sized reliability statistics')
        return result


class SupportReliabilityWeighting(nn.Sequential):
    """Paper SRW scorer with checkpoint-compatible numbered MLP layers."""

    def __init__(self):
        super().__init__(
            nn.Linear(len(QUALITY_FEATURES), 16), nn.Tanh(),
            nn.Linear(16, 1, bias=False),
        )
        nn.init.zeros_(self[-1].weight)

    def compute_weights(self, quality, uniform_mass=0.2):
        count = quality.shape[0]
        if count < 1:
            raise ValueError('Cannot aggregate an empty support set')
        scores = self(quality).squeeze(-1)
        return uniform_mass / count + (1 - uniform_mass) * scores.softmax(0)

    def aggregate(self, maps, quality, uniform_mass=0.2):
        count = maps.shape[0]
        weights = self.compute_weights(quality, uniform_mass)
        delta = weights - weights.new_full((count,), 1. / count)
        correction = (maps * delta.view(count, *([1] * (maps.ndim - 1)))).sum(0)
        return maps.mean(0) + correction, weights
