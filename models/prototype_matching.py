"""Prototype Matching Module (PMM): foreground-preserving lesion/background matching."""
import torch
from torch import nn
from torch.nn import functional as F
from .support_reliability import quality_statistics

def masked_mean(feature, weight):
    """Identical arithmetic to foreground-weighted pooling, including empty-region fallback."""
    return (feature * weight).sum((2, 3, 4)) / weight.sum((2, 3, 4)).clamp_min(1e-8)


def build_prototypes(feature, mask, image):
    """Build one whole-FG and up to two BG prototypes for one image.

    Native masks are average-pooled to the feature grid before masked pooling.
    Equal-to-P85 PET values belong to the high bin. Empty bins are skipped,
    exactly as in foreground/background cosine matching; quality statistics retain two zero-filled slots.
    """
    if feature.shape[0] != 1 or mask.shape[:2] != (1, 1) or image.shape[:2] != (1, 2):
        raise ValueError('Prototype construction expects one feature/image/mask')
    if tuple(mask.shape[-3:]) != tuple(image.shape[-3:]):
        raise ValueError('Support image and native mask grid differ')
    foreground_weight = F.adaptive_avg_pool3d(mask.float(), feature.shape[-3:])
    foreground = masked_mean(feature, foreground_weight)
    eligible = mask < .5
    parts, background_slots = [], [None, None]
    if eligible.any():
        pet = image[:, 1:2]
        values = pet[eligible]
        cuts = torch.quantile(values, values.new_tensor([.85]))
        limits = [None, *cuts, None]
        for slot, (low, high) in enumerate(zip(limits[:-1], limits[1:])):
            selected = (eligible
                        & (pet >= low if low is not None else torch.ones_like(eligible))
                        & (pet < high if high is not None else torch.ones_like(eligible)))
            if selected.any():
                weight = F.adaptive_avg_pool3d(selected.float(), feature.shape[-3:])
                prototype = masked_mean(feature, weight)
                parts.append(prototype)
                background_slots[slot] = (prototype, weight)
    background = torch.cat(parts, 0) if parts else masked_mean(feature, 1 - foreground_weight)
    return dict(foreground=foreground, background=background,
                foreground_weight=foreground_weight, background_slots=background_slots)


def match_prototypes(query_feature, prototypes, *, query_normalized=False):
    """Unscaled original FG-minus-max(BG) margin, supporting batched queries."""
    query = query_feature if query_normalized else F.normalize(query_feature, dim=1)
    foreground = F.normalize(prototypes['foreground'], dim=1)
    background = F.normalize(prototypes['background'], dim=1)
    a = (query * foreground[:, :, None, None, None]).sum(1, keepdim=True)
    b = ((query[:, None] * background[None, :, :, None, None, None])
         .sum(2).max(1, keepdim=True).values)
    return a - b


def compute_support_biases(query_feature, support_feature, masks, images, *, return_quality=False):
    """Return [M, 1, 1, D, H, W] original margins before averaging/scaling.

    This helper has no learned parameters and is intended to be checked directly
    against foreground/background cosine matching. Prototype count, pooling, normalization and reduction
    operations reproduce that implementation.
    """
    if query_feature.shape[0] != 1:
        raise ValueError('The official task contains exactly one Query')
    if support_feature.shape[0] != masks.shape[0] or masks.shape[0] != images.shape[0]:
        raise ValueError('Support feature/image/mask counts differ')
    if support_feature.shape[0] < 1:
        raise ValueError('At least one Support is required')
    query_unit = F.normalize(query_feature, dim=1)
    margins, summaries = [], []
    for i in range(support_feature.shape[0]):
        feature = support_feature[i:i + 1]
        prototypes = build_prototypes(feature, masks[i:i + 1], images[i:i + 1])
        margin = match_prototypes(query_unit, prototypes, query_normalized=True)
        margins.append(margin)
        if return_quality:
            summaries.append(quality_statistics(query_feature, feature, prototypes, margin))
    result = torch.stack(margins)
    return (result, torch.stack(summaries)) if return_quality else result


class PrototypeMatchingModule(nn.Module):
    """Construct support prototypes and return unscaled query bias maps."""

    def forward(self, query_feature, support_feature, masks, images, *, return_quality=False):
        return compute_support_biases(query_feature, support_feature, masks, images,
                                      return_quality=return_quality)
