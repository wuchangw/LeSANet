"""Reverse Prototype Supervision (RPS), active only in the training pathway."""
from torch import nn
from torch.nn import functional as F
from .prototype_matching import build_prototypes, match_prototypes


class ReversePrototypeSupervision(nn.Module):
    """Predict support masks from labeled-query prototypes using a fixed scale."""

    def __init__(self, scale=10.0):
        super().__init__()
        self.scale = scale

    def forward(self, query_feature, support_features, query_mask, query_image, output_size):
        prototypes = build_prototypes(query_feature, query_mask, query_image)
        reverse_bias = match_prototypes(support_features, prototypes)
        reverse_bias = reverse_bias * self.scale
        return F.interpolate(reverse_bias, size=output_size, mode='trilinear', align_corners=False)
