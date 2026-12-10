"""Native-resolution residual refinement backbone."""
import torch
from torch import nn
from torch.nn import functional as F

from . import lesion_refinement
from . import encoder_decoder


class NativeResolutionResidualHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.early = nn.Conv3d(channels, 8, 1)
        self.decoder = nn.Conv3d(channels, 8, 1)
        blocks = [nn.Conv3d(18, 16, 1), nn.GroupNorm(4, 16), nn.LeakyReLU(.01)]
        for dilation in (1, 2):
            blocks.extend([nn.Conv3d(16, 16, 3, padding=dilation, dilation=dilation, groups=16),
                           nn.Conv3d(16, 16, 1), nn.GroupNorm(4, 16), nn.LeakyReLU(.01)])
        blocks.append(nn.Conv3d(16, 1, 1))
        self.layers = nn.Sequential(*blocks)
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, early, fine, base):
        p = base.detach().sigmoid()
        contrast = F.max_pool3d(p, 3, 1, 1) + F.max_pool3d(-p, 3, 1, 1)
        return self.layers(torch.cat((self.early(early), self.decoder(fine), p, contrast), dim=1))


class ResidualRefinementNetwork(lesion_refinement.LesionRefinementNetwork):
    def __init__(self, seed):
        super().__init__('nnunet', f'paired_rank_s{seed}')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 5005)
            self.extra = encoder_decoder.LocalContextRefinement(self.cfg['channels'][-1], 5)
            nn.init.zeros_(self.extra.op[-1].weight)
            nn.init.zeros_(self.extra.op[-1].bias)
            self.final_residual = NativeResolutionResidualHead(self.cfg['channels'][0])
        self.cfg = dict(self.cfg, family='lesanet_final_k5_joint_v1', context_kernel=[5, 5, 5],
                        native_signed_residual=True, seed=seed)
        self._capture = False

    def encode(self, image):
        features = super().encode(image)
        if self._capture and self._early is None:
            self._early = features[0]
        return features

    def decode_features(self, features):
        outputs = super().decode_features(features)
        if self._capture:
            self._fine = outputs[-1]
        return outputs

    def forward(self, query, support=None, labels=None, *, return_parts=False):
        self._capture = True
        self._early = self._fine = None
        try:
            base = super().forward(query, support, labels)
            residual = self.final_residual(self._early, self._fine, base)
        finally:
            self._capture = False
            self._early = self._fine = None
        result = base + residual
        return (result, base, residual) if return_parts else result


def build_from_checkpoint(state):
    cfg = state['model_config']
    model = ResidualRefinementNetwork(cfg['seed'])
    if model.cfg != cfg:
        raise ValueError('Checkpoint architecture does not match LeSANet Final K5')
    model.load_state_dict(state['model'], strict=True)
    return model
