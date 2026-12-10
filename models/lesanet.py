"""LeSANet: PMM, SRW, DS, and training-only RPS for PET/CT segmentation."""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .encoder_decoder import EncoderDecoder
from .prototype_decoder import PrototypeDecoder
from .deep_supervision import DeepSupervisionNetwork
from .prototype_matching import PrototypeMatchingModule
from .support_reliability import QUALITY_FEATURES, SupportReliabilityWeighting
from .reverse_supervision import ReversePrototypeSupervision

FAMILY = 'lesanet_legacy48_reliable_reverse_v1'


VARIANTS = ('control', 'reliability', 'reverse', 'combined')


def configuration(variant, seed):
    if variant not in VARIANTS:
        raise ValueError(f'Unknown variant: {variant}')
    return dict(
        family=FAMILY,
        version=1,
        variant=variant,
        seed=int(seed),
        query_grid=[96, 96, 96],
        support_grid=[96, 96, 96],
        feature_grid=[48, 48, 48],
        feature_channels=64,
        support_count=2,
        foreground_prototypes_per_support=1,
        background_pet_quantile=.85,
        background_aggregation='max_nonempty_low_high_bins',
        prior_initial_scale=.1,
        prior_scale='exp(log_temperature).clamp(max=50)',
        deep_supervision_weight=.2,
        reliability_enabled=variant in ('reliability', 'combined'),
        reliability_hidden_channels=16,
        reliability_features=list(QUALITY_FEATURES),
        reliability_statistics_detached=True,
        reliability_uniform_mass=.2,
        reliability_final_layer_initialization='zero',
        reliability_aggregation='legacy_mean_plus_centered_weight_correction',
        reverse_enabled=variant in ('reverse', 'combined'),
        reverse_loss_weight=.05,
        reverse_loss_linear_ramp_epochs=10,
        reverse_query_prototypes='training_ground_truth_only',
        reverse_loss='mean_over_supports_of_0.5Dice_plus_0.5BCEWithLogits',
        reverse_empty_query_foreground='skip',
        reverse_scale=10.0,
        reverse_scale_learned=False,
        reverse_extra_encoder_calls=0,
        output_threshold=.5,
    )


class LeSANet(DeepSupervisionNetwork):
    def __init__(self, variant='combined', seed=42):
        # The parent initializes all existing parameters in their original order.
        super().__init__(seed)
        self.config = configuration(variant, seed)
        self.reliability_enabled = self.config['reliability_enabled']
        self.reverse_enabled = self.config['reverse_enabled']
        self.reliability = None
        if self.reliability_enabled:
            # Do not consume the original model/task RNG stream for new weights.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(int(seed) + 261126)
                self.reliability = SupportReliabilityWeighting()

        self.pmm = PrototypeMatchingModule()
        self.rps = ReversePrototypeSupervision(self.config['reverse_scale'])

    @property
    def srw(self):
        """SRW component; the registered name preserves existing checkpoint keys."""
        return self.reliability

    @property
    def ds(self):
        """DS head; the registered name preserves existing checkpoint keys."""
        return self.aux_head

    def weights_from_quality(self, quality):
        count = quality.shape[0]
        if count < 1:
            raise ValueError('Cannot aggregate an empty support set')
        if not self.reliability_enabled:
            return quality.new_full((count,), 1. / count)
        return self.reliability.compute_weights(quality, self.config['reliability_uniform_mass'])

    def aggregate(self, maps, quality=None):
        count = maps.shape[0]
        if not self.reliability_enabled:
            return maps.mean(0), maps.new_full((count,), 1. / count)
        if quality is None:
            raise ValueError('Reliability aggregation needs its summary features')
        return self.reliability.aggregate(maps, quality, self.config['reliability_uniform_mass'])

    def forward(self, query, supports, *, return_base=False, return_aux=False,
                reverse_target=None, return_training=False):
        if return_training and not self.training:
            raise ValueError('Training details cannot be requested in evaluation')
        if reverse_target is not None and not (self.training and return_training):
            raise ValueError('Query ground truth is accepted only for training details')
        if return_training and return_base:
            raise ValueError('Base-only inference is incompatible with training details')
        if return_training and self.reverse_enabled and reverse_target is None:
            raise ValueError('Reverse supervision requires the labelled training Query')
        if query.ndim != 5 or query.shape[:2] != (1, 2):
            raise ValueError('Expected one CT/PET Query, [1,2,D,H,W]')

        features = EncoderDecoder.encode(self, query)
        features[-1] = self.extra(features[-1])
        decode = (checkpoint(PrototypeDecoder.decode_features, self, features, use_reentrant=False)
                  if self.training else PrototypeDecoder.decode_features(self, features))
        base, _, dec48, _ = decode
        logits = base
        support_features = support_images = support_masks = weights = None
        if not return_base:
            if supports is None or len(supports) != 2:
                raise ValueError('Support images and labelled masks are required')
            image_batch, mask_batch = supports
            if image_batch.ndim != 6 or mask_batch.ndim != 6 or image_batch.shape[0] != 1 or mask_batch.shape[0] != 1:
                raise ValueError('Expected support [1,M,2,D,H,W] and mask [1,M,1,D,H,W]')
            support_images, support_masks = image_batch[0], mask_batch[0]
            if support_images.shape[0] != self.config['support_count'] or support_images.shape[1] != 2 or support_masks.shape[1] != 1:
                raise ValueError('The preregistered task uses exactly two labelled CT/PET Supports')
            support_features = EncoderDecoder.encode(self, support_images)[1]
            if self.reliability_enabled:
                maps, quality = self.pmm(features[1], support_features,
                    support_masks, support_images, return_quality=True)
                bias, weights = self.aggregate(maps, quality)
            else:
                maps = self.pmm(features[1], support_features, support_masks, support_images)
                bias, weights = self.aggregate(maps)
            # Original positive scale, not sigmoid(alpha), then one output add.
            bias = bias * self.log_temperature.exp().clamp(max=50)
            logits = base + F.interpolate(bias, size=base.shape[-3:], mode='trilinear', align_corners=False)

        aux = None
        if self.training and (return_aux or return_training):
            if tuple(dec48.shape[-3:]) != tuple(self.config['feature_grid']):
                raise ValueError('The original single DS head must read the 48-cubed decoder grid')
            aux = F.interpolate(self.aux_head(dec48), size=base.shape[-3:],
                                mode='trilinear', align_corners=False)

        if return_training:
            reverse_logits = None
            reverse_skipped_empty = False
            if self.reverse_enabled:
                if reverse_target.shape != base.shape:
                    raise ValueError('Reverse Query labels must remain on the native 96-cubed grid')
                if not torch.isfinite(reverse_target).all() or not ((reverse_target == 0) | (reverse_target == 1)).all():
                    raise ValueError('Reverse prototypes require finite binary training labels')
                if reverse_target.any():
                    reverse_logits = self.rps(features[1], support_features, reverse_target,
                                              query, support_masks.shape[-3:])
                else:
                    # Empty ROI is valid inside a positive scan; it must not
                    # teach a zero foreground prototype to erase Support lesions.
                    reverse_skipped_empty = True
            return dict(logits=logits, aux=aux, reverse_logits=reverse_logits,
                        reverse_targets=support_masks, support_weights=weights,
                        reverse_skipped_empty=reverse_skipped_empty)
        return (logits, aux) if return_aux else logits


def make_model(variant, seed=42):
    torch.manual_seed(int(seed))
    return LeSANet(variant, seed)


def build_from_checkpoint(state):
    cfg = state['model_config']
    if cfg.get('family') != FAMILY:
        raise ValueError(f'Expected {FAMILY}, got {cfg.get("family")}')
    net = make_model(cfg['variant'], cfg['seed'])
    if net.config != cfg:
        raise ValueError('Checkpoint configuration does not exactly match this model')
    net.load_state_dict(state['state_dict'], strict=True)
    return net
