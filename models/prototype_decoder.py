"""Prototype-conditioned decoder and residual refinement heads."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from . import feature_fusion

BACKBONES=['nnunet']
VARIANTS=['control','deep_supervision','logit_fusion','reverse_refine','uncertain_recovery','multikernel_detail']
BASE='largekernel__boundary__film__ohem'

def configuration(backbone,variant):
 assert backbone=='nnunet' and variant in VARIANTS
 c=feature_fusion.configuration(backbone,BASE)
 c.update(family='tmi_group8_decoder_screen_v1',variant=variant,base_variant=BASE,
          stage='FDG scratch32 train16 inner validation80epochs',
          decoder_change=variant,auxiliary_loss_weight=.1 if variant in ['deep_supervision','logit_fusion'] else 0.,
          label_resolution='all auxiliary logits upsampled to native96; never shrink GT',
          output_threshold=.5)
 return c

def zero(layer):
 nn.init.zeros_(layer.weight)
 if layer.bias is not None:nn.init.zeros_(layer.bias)
 return layer

class ResidualRefinementHead(nn.Module):
 def __init__(self,c,kernels=(3,)):
  super().__init__()
  self.reduce=nn.Sequential(nn.Conv3d(c,8,1),nn.LeakyReLU(.01))
  self.depth=nn.ModuleList([nn.Conv3d(8,8,k,padding=k//2,groups=8) for k in kernels])
  self.out=zero(nn.Conv3d(8,1,1))
 def forward(self,x):
  a=self.reduce(x)
  a=sum(F.leaky_relu(op(a),.01) for op in self.depth)/len(self.depth)
  return self.out(a)

class PrototypeDecoder(feature_fusion.FeatureFusionNetwork):
 def __init__(self,backbone,variant):
  super().__init__(backbone,BASE)
  self.cfg=configuration(backbone,variant);self.method=variant;self.parent='baseline'
  self.screen_variant=variant;self.disable_refinement=False;self.head_logits=[]
  # Preserve identical initialization of the complete original Group8.
  with torch.random.fork_rng(devices=[]):
   torch.manual_seed(170117)
   if variant in ['deep_supervision','logit_fusion']:
    self.refiners=nn.ModuleList([zero(nn.Conv3d(c,1,1)) for c in [128,64,32]])
   elif variant=='reverse_refine':
    self.refiners=nn.ModuleList([ResidualRefinementHead(64+2),ResidualRefinementHead(32+2)])
   elif variant=='uncertain_recovery':
    self.refiners=nn.ModuleList([nn.Sequential(nn.Conv1d(36,24,1),nn.LeakyReLU(.01),zero(nn.Conv1d(24,1,1)))])
   elif variant=='multikernel_detail':self.refiners=nn.ModuleList([ResidualRefinementHead(36,(1,3,5))])

 def decode_features(self,f):
  low=f[-1];features=[]
  for i in range(len(self.decoder.stages)):
   low=self.decoder.transpconvs[i](low)
   low=self.decoder.stages[i](torch.cat((low,f[-(i+2)]),1))
   features.append(low)
  return self.decoder.seg_layers[-1](low),features[-3],features[-2],features[-1]

 def forward(self,q,s=None,y=None):
  self.head_logits=[];self.aux=None
  if self.screen_variant=='control':return super().forward(q,s,y)
  f=self.encode(q);sf=self.encode(s[0]) if s is not None else None
  if self.extra is not None:f[-1]=self.extra(f[-1])
  if self.support is not None and sf is not None:f[-1]=self.support(f[-1],sf[-1],y[0])
  z,a,b,c=checkpoint(self.decode_features,f,use_reentrant=False) if self.training else self.decode_features(f)
  up=lambda t:F.interpolate(t,size=z.shape[-3:],mode='trilinear',align_corners=False)
  prior=up(self.cosine(f[1],sf[1],y[0],s[0])) if sf is not None else torch.zeros_like(z)
  z=z+prior
  if self.disable_refinement:return z
  if self.screen_variant in ['deep_supervision','logit_fusion']:
   residuals=[up(h(v)) for h,v in zip(self.refiners,[a,b,c])]
   self.head_logits=[z+r for r in residuals]
   # Averaging residuals preserves a single copy of the original cosine prior.
   return z if self.screen_variant=='deep_supervision' else z+sum(residuals)/3
  if self.screen_variant=='reverse_refine':
   for feat,head in zip([b,c],self.refiners):
    low=F.interpolate(z,size=feat.shape[-3:],mode='trilinear',align_corners=False)
    p=F.interpolate(prior,size=feat.shape[-3:],mode='trilinear',align_corners=False)
    r=head(torch.cat([feat*(1-low.sigmoid()),low,p],1))
    z=z+up(r)
   return z
  if self.screen_variant=='multikernel_detail':
   return z+self.refiners[0](torch.cat([c,q,z,prior],1))
  # Sparse point correction, with image-only candidates for confident false negatives.
  # No GT is read in selection; identical deterministic selection in train and eval.
  n=z[0,0].numel();p=z.sigmoid().flatten(2)
  uncertainty=-(p-.5).abs();pet=q[:,1:2].flatten(2)
  rank=pet*(1-p)
  u=uncertainty.topk(max(1,n//10),dim=-1).indices
  h=rank.topk(max(1,n//20),dim=-1).indices
  ids=torch.unique(torch.cat([u.flatten(),h.flatten()]),sorted=True)
  feature=torch.cat([c,q,z,prior],1).flatten(2).index_select(2,ids)
  residual=self.refiners[0](feature)
  correction=torch.zeros_like(z.flatten(2)).scatter(2,ids[None,None].expand_as(residual),residual)
  return z+correction.reshape_as(z)

 def objective(self,z,gt,components=None):
  loss=super().objective(z,gt,components)
  if self.head_logits:
   parts=[]
   for v in self.head_logits:
    p=v.sigmoid();parts.append(.5*F.binary_cross_entropy_with_logits(v,gt)+.5*(1-(2*(p*gt).sum()+1e-5)/(p.sum()+gt.sum()+1e-5)))
   loss=loss+.1*sum(parts)/len(parts)
  return loss

def build(backbone,variant):return PrototypeDecoder(backbone,variant)
def build_from_checkpoint(ck):
 c=ck['model_config'];assert c==configuration(c['backbone'],c['variant'])
 m=build(c['backbone'],c['variant']);m.load_state_dict(ck['model'],strict=True);return m
