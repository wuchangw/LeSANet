"""Context, detail, and support feature-fusion network definitions."""
import itertools
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from . import encoder_decoder
from .support_conditioning import LabelAttention, LabelFiLM, LabelPrototype

BACKBONES=['nnunet']
LEVELS=[['largekernel','global'],['boundary','detail'],['film','prototype'],['ohem','tversky']]
VARIANTS=['__'.join(x) for x in itertools.product(*LEVELS)]
def configuration(backbone,variant):
 assert backbone in BACKBONES and len(variant.split('__'))==4 and all(x in ['none',*level] for x,level in zip(variant.split('__'),LEVELS))
 c=encoder_decoder.configuration(backbone,'baseline')
 c.update(family='tmi_lesanet_retained_factorial_v1',variant=variant,modules=dict(zip(['context','detail','support','fp'],variant.split('__'))),stage='FDG inner32/16 retained factorial',initialization='scratch; shared baseline weights; zero-output structural branches',loss='original BCE/Dice plus unchanged boundary .05 and/or FP .1 auxiliary',conditioning='original cosine once; optional bottleneck support residual')
 return c

class FeatureFusionNetwork(encoder_decoder.EncoderDecoder):
 def __init__(self,backbone,variant):
  super().__init__(backbone,'baseline')
  self.cfg=configuration(backbone,variant);self.combo_variant=variant;self.parent='baseline';self.method='factorial';branch_rng=torch.get_rng_state().clone()
  self.context_kind,self.detail_kind,self.support_kind,self.fp_kind=variant.split('__')
  if self.context_kind=='largekernel':
   self.extra=encoder_decoder.LocalContextRefinement(self.cfg['channels'][-1],7);nn.init.zeros_(self.extra.op[-1].weight);nn.init.zeros_(self.extra.op[-1].bias)
  elif self.context_kind=='global':
   self.extra=encoder_decoder.GlobalContextAttention(self.cfg['channels'][-1]);nn.init.zeros_(self.extra.out.weight);nn.init.zeros_(self.extra.out.bias)
  self.detail=None;self.support=None
  if self.detail_kind=='detail':
   with torch.random.fork_rng(devices=[]):
    torch.set_rng_state(branch_rng);self.detail=encoder_decoder.LocalContextRefinement(self.cfg['channels'][0],3);nn.init.zeros_(self.detail.op[-1].weight);nn.init.zeros_(self.detail.op[-1].bias)
  if self.support_kind!='none':
   # Reproduce the retained single-arm constructor's initialization order,
   # independent of whether context or detail branches are also enabled.
   with torch.random.fork_rng(devices=[]):
    torch.set_rng_state(branch_rng);c=self.cfg['channels'][-1]
    candidates=[LabelAttention(c),LabelFiLM(c),LabelPrototype(c)]
    self.support=candidates[1 if self.support_kind=='film' else 2]
 def forward(self,q,s=None,y=None):
  self.aux=None;f=self.encode(q);sf=self.encode(s[0]) if s is not None else None
  if self.extra is not None:f[-1]=self.extra(f[-1])
  if self.detail is not None:f[0]=self.detail(f[0])
  if self.support is not None and sf is not None:f[-1]=self.support(f[-1],sf[-1],y[0])
  z=checkpoint(self.decoder,f,use_reentrant=False) if self.training else self.decoder(f)
  if sf is not None:z=z+F.interpolate(self.cosine(f[1],sf[1],y[0],s[0]),size=z.shape[-3:],mode='trilinear',align_corners=False)
  return z
 def objective(self,z,gt,components=None):
  # Exactly one original main loss, the same single-module auxiliary coefficients.
  p=z.sigmoid();bce=F.binary_cross_entropy_with_logits(z,gt);dice=1-(2*(p*gt).sum()+1e-5)/(p.sum()+gt.sum()+1e-5);loss=.5*bce+.5*dice
  if self.detail_kind=='boundary':
   edge=lambda x:F.max_pool3d(x,3,1,1)+F.max_pool3d(-x,3,1,1)
   target=edge(gt);error=(edge(p)-target).abs();band=target>.5
   auxiliary=(error[band].mean()+error[~band].mean())/2 if band.any() and (~band).any() else error.mean()
   loss=loss+.05*auxiliary
  if self.fp_kind=='ohem':
   neg=F.softplus(z[gt<.5]);hard=neg.topk(max(1,int(neg.numel()*.1))).values.mean() if neg.numel() else z.sum()*0;pos=F.softplus(-z[gt>.5]).mean() if (gt>.5).any() else z.sum()*0;loss=loss+.1*(hard+pos)/2
  elif self.fp_kind=='tversky':
   tp=(p*gt).sum();fp=(p*(1-gt)).sum();fn=((1-p)*gt).sum();loss=loss+.1*(1-(tp+1e-5)/(tp+.7*fp+.3*fn+1e-5))
  return loss
def build(backbone,variant):return FeatureFusionNetwork(backbone,variant)
def build_from_checkpoint(ck):
 c=ck['model_config'];assert c==configuration(c['backbone'],c['variant']);m=build(c['backbone'],c['variant']);m.load_state_dict(ck['model'],strict=True);return m
