"""Native-grid prototype context variants and checkpoint loading."""
import math

import numpy as np
import torch
from scipy.ndimage import find_objects, generate_binary_structure, label
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .encoder_decoder import EncoderDecoder
from .residual_refinement import ResidualRefinementNetwork
from .prototype_decoder import PrototypeDecoder


FAMILY = 'lesanet_fdg_native96_context_v1'
MODES = ('decoder', 'whole_prototype', 'lesion_prototypes', 'lesion_prototypes_ds')
GRID = (96, 96, 96)
TEMPERATURE = 0.20
SCORE_CHUNK = 32768
BACKGROUND_QUANTILE = 0.85
ALPHA_MAX = 1.0
ALPHA_INITIAL = 0.1


def support_regions(image, mask, mode):
    """Return flat foreground indices grouped within the visible support crop."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != GRID or image.shape != (2, *GRID) or mode not in MODES[1:]:
        raise ValueError('Expected a native 96³ support crop and a prototype mode')
    if mode == 'whole_prototype':
        groups = (np.flatnonzero(mask),) if mask.any() else ()
    else:
        components, count = label(mask, structure=generate_binary_structure(3, 3))
        groups = []
        for component_id, bounds in enumerate(find_objects(components, max_label=count), 1):
            coords = np.nonzero(components[bounds] == component_id)
            native = tuple(axis + span.start for axis, span in zip(coords, bounds))
            groups.append(np.ravel_multi_index(native, GRID))
        groups = tuple(groups)
    outside = ~mask
    pet = image[1]
    if outside.any():
        cutoff = np.quantile(pet[outside], BACKGROUND_QUANTILE)
        outside &= pet >= cutoff
    return groups, np.ascontiguousarray(outside.reshape(-1))


def foreground_score(query, prototypes):
    if prototypes.shape[0] == 0:
        return query.new_zeros(query.shape[0])
    similarities = query @ prototypes.T
    if prototypes.shape[0] == 1:
        return similarities[:, 0]
    return TEMPERATURE * (
        torch.logsumexp(similarities / TEMPERATURE, dim=1) - math.log(prototypes.shape[0])
    )


def model_config(mode, seed):
    cfg = dict(family=FAMILY, mode=mode, seed=seed, grid=list(GRID),
                temperature=TEMPERATURE, background_quantile=BACKGROUND_QUANTILE,
                alpha_max=ALPHA_MAX, alpha_initial=ALPHA_INITIAL, connectivity=26)
    if mode == 'lesion_prototypes_ds':
        cfg['deep_supervision_weight'] = .2
    return cfg


class NativePrototypeContext(ResidualRefinementNetwork):
    def __init__(self, mode, seed):
        if mode not in MODES:
            raise ValueError(f'Unknown context mode: {mode}')
        super().__init__(seed)
        self.final_residual = None
        self.support = None
        self.refiners = None
        del self.log_temperature
        self.config = model_config(mode, seed)
        self.mode = mode
        self.aux_head = nn.Conv3d(self.cfg['channels'][1], 1, 1) if mode == 'lesion_prototypes_ds' else None
        initial_logit = math.log(ALPHA_INITIAL / (ALPHA_MAX - ALPHA_INITIAL))
        self.alpha_logit = (nn.Parameter(torch.tensor(initial_logit))
                            if mode != 'decoder' else None)

    def _pool_support(self, image, groups, background):
        # Reuse exactly the pre-downsampling stage used on the query.
        features = self.encoder.stages[0](image)[0].flatten(1)
        foreground = [features.index_select(1, indices).mean(dim=1) for indices in groups]
        foreground = (torch.stack(foreground) if foreground
                      else features.new_empty((0, features.shape[0])))
        weights = background.to(features.dtype)
        background = (features @ weights) / weights.sum().clamp_min(1)
        return F.normalize(foreground, dim=1), F.normalize(background, dim=0)

    def _support_bias(self, query, supports):
        query_vectors = F.normalize(query.flatten(2)[0].T, dim=1)
        scores = []
        for image, groups, background in supports:
            pool = checkpoint(self._pool_support, image, groups, background, use_reentrant=False) if self.training else self._pool_support(image, groups, background)
            fg, bg = pool
            foreground = torch.cat([
                checkpoint(foreground_score, chunk, fg, use_reentrant=False)
                if self.training and fg.shape[0] > 1 else foreground_score(chunk, fg)
                for chunk in query_vectors.split(SCORE_CHUNK)
            ])
            scores.append(foreground - query_vectors @ bg)
        return torch.stack(scores).mean(0).reshape(1, 1, *GRID)

    def forward(self, query, supports=None, *, return_base=False, return_aux=False):
        if query.shape != (1, 2, *GRID):
            raise ValueError('Expected one native 96³ CT/PET query crop')
        features = EncoderDecoder.encode(self, query)
        features[-1] = self.extra(features[-1])
        decode = checkpoint(PrototypeDecoder.decode_features, self, features, use_reentrant=False) if self.training else PrototypeDecoder.decode_features(self, features)
        base = decode[0]
        if self.mode == 'decoder' or return_base:
            return base
        if not supports:
            raise ValueError('A prototype arm requires at least one support')
        bias = self._support_bias(features[0], supports)
        logits = base + ALPHA_MAX * self.alpha_logit.sigmoid() * bias
        if return_aux:
            dec48 = decode[2]
            assert self.training and self.aux_head is not None and dec48.shape[-3:] == (48, 48, 48)
            aux = F.interpolate(self.aux_head(dec48), size=GRID, mode='trilinear', align_corners=False)
            return logits, aux
        return logits


def build_from_checkpoint(state):
    cfg = state['model_config']
    if cfg != model_config(cfg['mode'], cfg['seed']):
        raise ValueError(f'Incompatible native-context checkpoint: {cfg}')
    model = NativePrototypeContext(cfg['mode'], cfg['seed'])
    model.load_state_dict(state['state_dict'], strict=True)
    return model
