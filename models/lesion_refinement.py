"""Lesion-candidate refinement and auxiliary ranking objectives."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from . import prototype_decoder

BACKBONES = ['nnunet']
METHODS = ('control', 'local_pet', 'center_heatmap', 'paired_rank')
VARIANTS = [f'{method}_s{seed}' for seed in (42, 43) for method in METHODS]


def local_pet_score(pet):
    background = pet
    for axis in range(3):
        kernel = [1, 1, 1]
        kernel[axis] = 7
        padding = [k // 2 for k in kernel]
        background = F.avg_pool3d(background, kernel, stride=1, padding=padding, count_include_pad=False)
    return pet - background


def peak_priority(score, expand):
    peaks = score == F.max_pool3d(score, 3, 1, 1)
    peak_score = score.masked_fill(~peaks, -torch.inf)
    if expand:
        peak_score = F.max_pool3d(peak_score, 3, 1, 1)
    return peak_score


@torch.no_grad()
def candidate_indices(base, pet, method, heatmap=None):
    assert base.shape[0] == 1
    n = base.numel()
    prob = base.sigmoid().flatten(2)
    boundary = (-(prob - .5).abs()).topk(max(1, n // 10), dim=-1).indices.flatten()
    old_recovery = (pet.flatten(2) * (1 - prob)).topk(max(1, n // 20), dim=-1).indices.flatten()
    old_ids = torch.unique(torch.cat((boundary, old_recovery)), sorted=True)
    if method in ('control', 'paired_rank'):
        return old_ids
    score = local_pet_score(pet) if method == 'local_pet' else heatmap
    priority = peak_priority(score, expand=True).flatten()
    # Prefer peak neighborhoods. Backfill with the underlying score, keeping
    # the enlarged neighborhoods within exactly the old union's point budget.
    score = score.flatten()
    order_score = torch.where(torch.isfinite(priority), priority - score.min() + 1,
                              score - score.max())
    order_score[boundary] = -torch.inf
    extra = order_score.topk(old_ids.numel() - boundary.numel()).indices
    return torch.cat((boundary, extra)).sort().values


def center_targets(components):
    coords = torch.nonzero(components[0, 0], as_tuple=False)
    centers = torch.zeros_like(components, dtype=torch.float32)
    if len(coords):
        ids = components[0, 0][coords.unbind(1)]
        for index in ids.unique():
            points = coords[ids == index]
            centroid = points.float().mean(0)
            nearest = ((points - centroid).square().sum(1)).argmin()
            center = tuple(points[nearest].unbind())
            centers[(0, 0) + center] = 1
    halo = .35 * F.max_pool3d(centers, 5, 1, 2)
    return torch.maximum(halo, .7 * F.max_pool3d(centers, 3, 1, 1)), centers.bool()


def heatmap_loss(logits, components):
    halo, centers = center_targets(components)
    p = logits.sigmoid()
    positives = (1 - p).square() * F.softplus(-logits)
    negatives = (1 - halo).pow(4) * p.square() * F.softplus(logits)
    hard = negatives[~centers]
    background = hard.topk(max(1, hard.numel() // 100)).values.mean() if hard.numel() else logits.sum() * 0
    return .5 * (positives[centers].mean() + background) if centers.any() else background


def pairwise_loss(base, refined, components, candidates):
    """A missed component gets one positive against equally many hard negatives."""
    flat_gt = components.flatten()
    flat_base = base.detach().flatten()
    selected_ids = flat_gt[candidates]
    missed = flat_gt[(flat_gt > 0) & (flat_base <= 0)].unique()
    found = flat_gt[(flat_gt > 0) & (flat_base > 0)].unique()
    missed = missed[~torch.isin(missed, found)]
    positions = []
    for lesion in missed:
        hits = torch.where(selected_ids == lesion)[0]
        if hits.numel():
            positions.append(hits[flat_base[candidates[hits]].argmax()])
    background = torch.where(selected_ids == 0)[0]
    if not positions or not background.numel():
        return refined.sum() * 0, 0
    positive = refined[torch.stack(positions)]
    count = min(len(positions), background.numel())
    hardest = refined[background].detach().topk(count).indices
    negative = refined[background[hardest]]
    loss = F.softplus(1 - (positive[:, None] - negative[None, :])).mean()
    return loss, len(positions)


class LesionRefinementNetwork(prototype_decoder.PrototypeDecoder):
    def __init__(self, backbone, variant):
        super().__init__(backbone, 'uncertain_recovery')
        self.method, seed = variant.rsplit('_s', 1)
        self.variant = variant
        self.cfg = dict(self.cfg, family='tmi_group8_smalllesion_two_seed_v1',
                        variant=variant, method=self.method, seed=int(seed),
                        auxiliary_loss_weight=.05 if self.method in ('center_heatmap', 'paired_rank') else 0.)
        self.disabled = set()
        if self.method == 'center_heatmap':
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(2112026 + int(seed))
                self.center_head = nn.Sequential(
                    nn.Conv3d(self.cfg['channels'][0] + 2, 8, 1),
                    nn.LeakyReLU(.01),
                    nn.Conv3d(8, 8, 3, padding=1, groups=8),
                    nn.LeakyReLU(.01),
                    nn.Conv3d(8, 1, 1),
                )
                nn.init.constant_(self.center_head[-1].bias, -2.2)

    def forward(self, q, s=None, y=None):
        self.aux = None
        self.head_logits = []
        self.last_base_logits = self.last_correction = self.last_candidate_mask = None
        self.heatmap = self.rank_logits = None
        f = self.encode(q)
        sf = self.encode(s[0]) if s is not None else None
        if self.extra is not None:
            f[-1] = self.extra(f[-1])
        if self.support is not None and sf is not None:
            f[-1] = self.support(f[-1], sf[-1], y[0])
        z, _, _, fine = checkpoint(self.decode_features, f, use_reentrant=False) if self.training else self.decode_features(f)
        prior = torch.zeros_like(z)
        if sf is not None:
            prior = F.interpolate(self.cosine(f[1], sf[1], y[0], s[0]), size=z.shape[-3:], mode='trilinear', align_corners=False)
        base = z + prior
        if self.disable_refinement or 'refiners' in self.disabled:
            return base
        if self.method == 'center_heatmap':
            self.heatmap = self.center_head(torch.cat((f[0].detach(), q), dim=1))
        ids = candidate_indices(base, q[:, 1:2], self.method, self.heatmap)
        features = torch.cat((fine, q, base, prior), dim=1).flatten(2).index_select(2, ids)
        residual = self.refiners[0](features)
        correction = torch.zeros_like(base.flatten(2)).scatter(2, ids[None, None], residual).reshape_as(base)
        self.last_base_logits = base.detach()
        self.last_correction = correction
        self.last_candidate_mask = torch.zeros_like(base.flatten(), dtype=torch.bool).scatter_(0, ids, True).reshape_as(base)
        self.ids = ids
        if self.method == 'paired_rank' and self.training:
            self.rank_logits = base.detach().flatten()[ids] + self.refiners[0](features.detach()).flatten()
        return base + correction

    def objective(self, z, gt, components=None):
        loss = prototype_decoder.feature_fusion.FeatureFusionNetwork.objective(self, z, gt, components)
        if self.method == 'center_heatmap':
            loss = loss + .05 * heatmap_loss(self.heatmap, components)
        elif self.method == 'paired_rank':
            extra, count = pairwise_loss(self.last_base_logits, self.rank_logits, components, self.ids)
            self.last_rank_pairs = count
            loss = loss + .05 * extra
        return loss


def build(backbone, variant):
    assert backbone in BACKBONES and variant in VARIANTS
    return LesionRefinementNetwork(backbone, variant)


def build_from_checkpoint(ck):
    cfg = ck['model_config']
    model = build(cfg['backbone'], cfg['variant'])
    assert model.cfg == cfg
    model.load_state_dict(ck['model'], strict=True)
    return model
