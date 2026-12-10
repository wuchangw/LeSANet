"""Support-conditioned attention, feature modulation, and prototype layers."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from . import encoder_decoder
BACKBONES=['nnunet']; METHODS=['label_attention','label_film','label_prototype']; VARIANTS=['baseline__'+m for m in METHODS]
def configuration(backbone,variant):
 assert backbone in BACKBONES and variant in VARIANTS
 c=encoder_decoder.configuration(backbone,'baseline'); c.update(family='tmi_lesanet_m3_support_v1',variant=variant,parent='baseline',method=variant.split('__')[1],stage='FDG module3 single arms',initialization='scratch zero-output support residual',loss='original .5BCE+.5foregroundSoftDice',support='M2 labels original cosine prior retained once'); return c
def proto(s,m):
 w=F.adaptive_avg_pool3d(m.float(),s.shape[-3:]); fg=(s*w).sum((0,2,3,4))/(w.sum((0,2,3,4)).clamp_min(1e-6)); bg=(s*(1-w)).sum((0,2,3,4))/((1-w).sum((0,2,3,4)).clamp_min(1e-6)); return fg,bg
class LabelAttention(nn.Module):
 def __init__(self,c):
  super().__init__(); self.q=nn.Conv3d(c,64,1); self.k=nn.Linear(c,64); self.v=nn.Linear(c,64); self.out=nn.Conv3d(64,c,1); nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
 def forward(self,q,s,m):
  fg,bg=proto(s,m); tok=torch.stack([fg,bg]).mean(0,keepdim=True); qq=self.q(q).flatten(2).transpose(1,2); kk=self.k(tok).unsqueeze(0); vv=self.v(tok).unsqueeze(0); a=(qq*kk).sum(-1,keepdim=True)/8; v=(a.sigmoid()*vv).transpose(1,2).reshape(q.shape[0],64,*q.shape[2:]); return q+.1*self.out(v)
class LabelFiLM(nn.Module):
 def __init__(self,c):
  super().__init__(); self.net=nn.Sequential(nn.Linear(2*c,128),nn.LeakyReLU(.01),nn.Linear(128,2*c)); nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,q,s,m):
  fg,bg=proto(s,m); g,b=self.net(torch.cat([fg,bg],-1)).chunk(2,-1); return q*(1+.1*g.tanh()[None,:,None,None,None])+.1*b[None,:,None,None,None]
class LabelPrototype(nn.Module):
 def __init__(self,c):
  super().__init__(); self.out=nn.Conv3d(c,c,1);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
 def forward(self,q,s,m):
  fg,bg=proto(s,m); d=(fg-bg)[None,:,None,None,None].expand_as(q); return q+.1*self.out(d)
class SupportConditionedNetwork(encoder_decoder.EncoderDecoder):
 def __init__(self,backbone,variant):
  super().__init__(backbone,'baseline'); self.variant=variant;self.parent='baseline';self.method=variant.split('__')[1];self.cfg=configuration(backbone,variant);c=self.cfg['channels'][-1]; self.support={'label_attention':LabelAttention(c),'label_film':LabelFiLM(c),'label_prototype':LabelPrototype(c)}[self.method]
 def forward(self,q,s=None,y=None):
  self.aux=None;f=self.encode(q);sf=self.encode(s[0]) if s is not None else None
  if sf is not None:f[-1]=self.support(f[-1],sf[-1],y[0])
  z=checkpoint(self.decoder,f,use_reentrant=False) if self.training else self.decoder(f)
  if sf is not None:z=z+F.interpolate(self.cosine(f[1],sf[1],y[0],s[0]),size=z.shape[-3:],mode='trilinear',align_corners=False)
  return z
 def objective(self,z,gt,components=None):
  p=z.sigmoid();return .5*F.binary_cross_entropy_with_logits(z,gt)+.5*(1-(2*(p*gt).sum()+1e-5)/(p.sum()+gt.sum()+1e-5))
def build(backbone,variant):return SupportConditionedNetwork(backbone,variant)
def build_from_checkpoint(ck):
 c=ck['model_config'];assert c==configuration(c['backbone'],c['variant']);m=build(c['backbone'],c['variant']);m.load_state_dict(ck['model'],strict=True);return m
