"""Behavioral checks for the paper-named PMM, SRW, and RPS components."""
import torch

from models.prototype_matching import build_prototypes
from models.support_reliability import SupportReliabilityWeighting
from models.reverse_supervision import ReversePrototypeSupervision


def test_pmm_preserves_single_voxel_foreground():
    features = torch.arange(16, dtype=torch.float32).reshape(1, 2, 2, 2, 2)
    image = torch.zeros(1, 2, 4, 4, 4)
    mask = torch.zeros(1, 1, 4, 4, 4)
    mask[0, 0, 0, 0, 0] = 1
    prototypes = build_prototypes(features, mask, image)
    assert prototypes['foreground_weight'][0, 0, 0, 0, 0] == 0.125
    torch.testing.assert_close(prototypes['foreground'], features[:, :, 0, 0, 0])
    assert torch.isfinite(prototypes['background']).all()


def test_srw_initial_weights_and_support_permutation():
    torch.manual_seed(9)
    srw = SupportReliabilityWeighting()
    quality = torch.randn(2, 10)
    maps = torch.randn(2, 1, 1, 4, 4, 4)
    bias, weights = srw.aggregate(maps, quality)
    torch.testing.assert_close(weights, torch.tensor([0.5, 0.5]))
    torch.testing.assert_close(bias, maps.mean(0), rtol=0, atol=0)
    with torch.no_grad():
        srw[-1].weight.normal_()
    bias, weights = srw.aggregate(maps, quality)
    reordered, reordered_weights = srw.aggregate(maps.flip(0), quality.flip(0))
    torch.testing.assert_close(bias, reordered)
    torch.testing.assert_close(weights, reordered_weights.flip(0))
    assert (weights >= 0.1).all()
    torch.testing.assert_close(weights.sum(), torch.tensor(1.0))


def test_rps_propagates_gradients_to_both_feature_branches():
    torch.manual_seed(11)
    query_features = torch.randn(1, 4, 2, 2, 2, requires_grad=True)
    support_features = torch.randn(2, 4, 2, 2, 2, requires_grad=True)
    image = torch.randn(1, 2, 4, 4, 4)
    mask = torch.zeros(1, 1, 4, 4, 4)
    mask[..., :2, :2, :2] = 1
    logits = ReversePrototypeSupervision()(query_features, support_features, mask, image, (4, 4, 4))
    assert logits.shape == (2, 1, 4, 4, 4)
    logits.square().mean().backward()
    for features in (query_features, support_features):
        assert features.grad is not None
        assert torch.isfinite(features.grad).all()
        assert features.grad.abs().sum() > 0
