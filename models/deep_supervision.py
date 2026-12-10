"""Prototype segmentation backbone with decoder deep supervision (DS)."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .encoder_decoder import EncoderDecoder
from .residual_refinement import ResidualRefinementNetwork
from .prototype_decoder import PrototypeDecoder

from .native_prototype_context import NativePrototypeContext, build_from_checkpoint as native_load


INIT_SEED = 43
prior = True
ds = True
FAMILY = 'lesanet_psma_matched_fdg_candidates_v1'
DS_MODE = 'legacy48_prototype_ds'

class DeepSupervisionHead(nn.Conv3d):
    """DS projection from 48-cubed decoder features to foreground logits."""

    def __init__(self, channels):
        super().__init__(channels, 1, 1)


class PrototypeSegmentationNetwork(ResidualRefinementNetwork):
    def __init__(self, seed):
        super().__init__(seed)
        self.final_residual=None
        self.support=None
        self.refiners=None
        self.log_temperature.data.fill_(math.log(.1))
        self.log_temperature.requires_grad_(prior)
        self.aux_head=DeepSupervisionHead(self.cfg['channels'][1]) if ds else None

    def forward(self,q,s,y,*,return_base=False):
        features=EncoderDecoder.encode(self,q)
        features[-1]=self.extra(features[-1])
        decode=checkpoint(PrototypeDecoder.decode_features,self,features,use_reentrant=False) if self.training else PrototypeDecoder.decode_features(self,features)
        logit,_,dec48,_=decode
        if prior and not return_base:
            assert s is not None and y is not None
            support=EncoderDecoder.encode(self,s[0])[1]
            p=self.cosine(features[1],support,y[0],s[0])
            logit=logit+F.interpolate(p,size=logit.shape[-3:],mode='trilinear',align_corners=False)
        aux=None
        if self.training and ds:
            assert dec48.shape[-3:]==(48,48,48)
            aux=F.interpolate(self.aux_head(dec48),size=logit.shape[-3:],mode='trilinear',align_corners=False)
        return logit,aux

class DeepSupervisionNetwork(PrototypeSegmentationNetwork):
    def __init__(self, seed):
        super().__init__(seed)
        self.config = dict(family=FAMILY, mode=DS_MODE, seed=seed,
                           feature_grid=[48,48,48], deep_supervision_weight=.2,
                           prior_initial_scale=.1)

    def forward(self, query, supports, *, return_base=False, return_aux=False):
        support, masks = supports
        z, aux = super().forward(query, support, masks, return_base=return_base)
        return (z, aux) if return_aux else z


def make_model(mode, seed):
    torch.manual_seed(seed)
    if mode == DS_MODE:
        return DeepSupervisionNetwork(seed)
    return NativePrototypeContext(mode, seed)


def build_from_checkpoint(state):
    cfg = state['model_config']
    if cfg.get('family') != FAMILY:
        return native_load(state)
    net = make_model(cfg['mode'], cfg['seed'])
    if net.config != cfg:
        raise ValueError(f'Incompatible PSMA checkpoint: {cfg}')
    net.load_state_dict(state['state_dict'], strict=True)
    return net
